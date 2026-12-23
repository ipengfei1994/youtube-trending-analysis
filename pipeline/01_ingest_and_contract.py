"""阶段 01｜原始数据读取、契约校验与清洗建表。

从 raw/ 的 10 国每日榜单 CSV + 类目 JSON 出发，产出「国家 + 视频」分析主表。
本阶段处理四类数据问题：

1. 同日重复：同一 (country, video_id, trending_date) 出现多行 → 保留当日 views 最大行；
2. 分析单元：同一视频在榜多日 → 合并为一行，以峰值记录统一观看量与互动指标；
3. 时区换算：publish_time 为 UTC → 按国家代表时区换算为当地时间后再取小时/星期；
4. 无效记录：video_error_or_removed、views <= 0、发布晚于首次上榜 → 显式剔除并留痕。

输出：
    data/master.parquet          分析主表（一行 = 一个国家的一条视频）
    data/quality_report.json     数据契约与质量审计结果
    data/ingest_audit.csv        按国家的逐项审计表
    data/data_dictionary.csv     主表字段字典
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG

# 数据契约：每列的期望类型与允许的空值率上限
CONTRACT = {
    "video_id": ("string", 0.0),
    "trending_date": ("datetime64[ns]", 0.0),
    "title": ("string", 0.0),
    "channel_title": ("string", 0.0),
    "category_id": ("numeric", 0.0),
    "publish_time": ("string", 0.0),
    "tags": ("string", 1.0),
    "views": ("numeric", 0.0),
    "likes": ("numeric", 1.0),
    "dislikes": ("numeric", 1.0),
    "comment_count": ("numeric", 1.0),
    "comments_disabled": ("bool", 0.0),
    "ratings_disabled": ("bool", 0.0),
    "video_error_or_removed": ("bool", 0.0),
    "description": ("string", 1.0),
}


def load_categories(country: str) -> dict[str, str]:
    p = CFG.RAW / f"{country}_category_id.json"
    with p.open(encoding="utf-8") as f:
        return {item["id"]: item["snippet"]["title"] for item in json.load(f)["items"]}


def check_contract(df: pd.DataFrame, country: str) -> dict:
    """逐列核对列名、类型族与空值率，返回审计字典；违反契约直接失败。"""
    missing = set(CONTRACT) - set(df.columns)
    if missing:
        raise ValueError(f"[{country}] 缺少契约列: {sorted(missing)}")
    report = {}
    for col, (kind, max_null) in CONTRACT.items():
        s = df[col]
        null_rate = float(s.isna().mean())
        if kind == "numeric":
            ok = pd.api.types.is_numeric_dtype(s)
        elif kind == "bool":
            ok = pd.api.types.is_bool_dtype(s)
        elif kind == "datetime64[ns]":
            ok = pd.api.types.is_datetime64_any_dtype(s)
        else:
            ok = pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s)
        if not ok or null_rate > max_null:
            raise ValueError(f"[{country}] 契约失败 {col}: kind={kind} ok={ok} null={null_rate:.4f}")
        report[col] = {"null_rate": round(null_rate, 6), "type_ok": bool(ok)}
    return report


def count_tags(s: object) -> int:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 0
    text = str(s).strip()
    if text in ("", "[none]"):
        return 0
    return len([t for t in text.split("|") if t.strip()])


def load_country(country: str) -> tuple[pd.DataFrame, dict]:
    path = CFG.RAW / f"{country}videos.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    # 原始 CSV 个别字节非合法 UTF-8，replace 仅影响极少数非关键标题字符
    df = pd.read_csv(path, usecols=CFG.USECOLS, encoding="utf-8", encoding_errors="replace")
    df["country"] = country

    audit = {"country": country, "raw_rows": int(len(df))}

    # 日期解析：trending_date 为当地日期 17.14.11 -> 2017-11-14
    df["trending_date"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m")
    check_contract(df, country)
    pub_utc = pd.to_datetime(df["publish_time"], utc=True, errors="coerce")
    audit["publish_time_parse_fail"] = int(pub_utc.isna().sum())
    df["publish_utc"] = pub_utc.dt.tz_convert(None)
    df["publish_local"] = pub_utc.dt.tz_convert(ZoneInfo(CFG.TIMEZONES[country])).dt.tz_localize(None)

    cat_map = load_categories(country)
    df["category"] = df["category_id"].astype(str).map(cat_map).fillna("Unknown")

    # 重复与异常审计（在清洗之前记录）
    audit["duplicate_same_day"] = int(df.duplicated(["video_id", "trending_date"]).sum())
    audit["error_or_removed"] = int(df["video_error_or_removed"].sum())
    audit["views_le_zero"] = int((df["views"] <= 0).sum())
    audit["comments_disabled"] = float(df["comments_disabled"].mean())
    audit["ratings_disabled"] = float(df["ratings_disabled"].mean())
    audit["tags_none_share"] = float(df["tags"].fillna("").str.strip().eq("[none]").mean())

    # 文本统计量在每日记录层计算，合并后取峰值记录行
    df["tags_count"] = df["tags"].map(count_tags)
    df["title_length"] = df["title"].fillna("").str.len()
    df["description_length"] = df["description"].fillna("").str.len()
    df["desc_has_url"] = df["description"].fillna("").str.contains(
        r"https?://", case=False, regex=True).astype("int8")
    return df, audit


def build_master() -> pd.DataFrame:
    frames, audits = [], []
    for country in CFG.COUNTRIES:
        d, a = load_country(country)
        frames.append(d)
        audits.append(a)
    snap = pd.concat(frames, ignore_index=True)

    # 同日重复：保留观看量最高的记录
    before = len(snap)
    snap = snap.sort_values(["country", "video_id", "trending_date", "views"],
                            ascending=[True, True, True, False])
    snap = snap.drop_duplicates(["country", "video_id", "trending_date"], keep="first")
    dedup = before - len(snap)

    # 按 (country, video_id) 合并
    g = snap.groupby(["country", "video_id"], sort=False)
    agg = g.agg(
        channel_title=("channel_title", "first"),
        category=("category", "first"),
        title=("title", "first"),
        publish_local=("publish_local", "first"),
        publish_utc=("publish_utc", "first"),
        first_trending=("trending_date", "min"),
        last_trending=("trending_date", "max"),
        n_snapshots=("trending_date", "size"),
        peak_views=("views", "max"),
    ).reset_index()

    # 峰值记录行：互动指标与元数据统一取该行口径
    peak_idx = g["views"].idxmax()
    peak = snap.loc[peak_idx, [
        "country", "video_id", "likes", "dislikes", "comment_count",
        "comments_disabled", "ratings_disabled", "video_error_or_removed",
        "tags", "tags_count", "title_length", "description_length", "desc_has_url",
    ]]

    master = agg.merge(peak, on=["country", "video_id"], how="left", validate="one_to_one")
    master["days_on_trending"] = (master["last_trending"] - master["first_trending"]).dt.days + 1
    master["days_to_trend"] = (master["first_trending"] - master["publish_local"].dt.normalize()).dt.days
    master["publish_hour_local"] = master["publish_local"].dt.hour
    master["publish_weekday_local"] = master["publish_local"].dt.day_of_week  # 0 = Mon
    master["publish_hour_utc"] = master["publish_utc"].dt.hour
    master["publish_weekday_utc"] = master["publish_utc"].dt.day_of_week
    master["publish_date_local"] = master["publish_local"].dt.normalize()

    # 剔除规则留痕
    n_before_filter = len(master)
    mask_err = master["video_error_or_removed"].fillna(False).astype(bool)
    mask_views = master["peak_views"].fillna(0) <= 0
    mask_time = master["days_to_trend"].isna() | (master["days_to_trend"] < 0)
    drops = {
        "video_error_or_removed": int(mask_err.sum()),
        "peak_views_le_zero": int(mask_views.sum()),
        "days_to_trend_negative": int((mask_time & ~mask_err & ~mask_views).sum()),
    }
    master = master[~(mask_err | mask_views | mask_time)].copy()
    master["log10_views"] = np.log10(master["peak_views"])

    # 数据契约断言（失败即中止，不允许脏数据进入下游）
    assert not master.duplicated(["country", "video_id"]).any(), "主键不唯一"
    assert (master["peak_views"] > 0).all(), "存在非正观看量"
    assert (master["days_on_trending"] >= 1).all(), "在榜天数异常"
    assert (master["days_to_trend"] >= 0).all(), "发布晚于上榜"
    assert master["publish_hour_local"].between(0, 23).all(), "本地小时越界"
    assert master["country"].isin(CFG.COUNTRIES).all(), "国家代码异常"

    CFG.DATA.mkdir(parents=True, exist_ok=True)
    master.to_parquet(CFG.DATA / "master.parquet", index=False)

    audit_df = pd.DataFrame(audits)
    audit_df["duplicate_removed"] = dedup
    audit_df.to_csv(CFG.DATA / "ingest_audit.csv", index=False, encoding="utf-8-sig")

    quality = {
        "raw_snapshots": int(audit_df["raw_rows"].sum()),
        "duplicate_same_day_removed": int(dedup),
        "video_country_groups_before_filter": int(n_before_filter),
        "excluded": drops,
        "master_rows": int(len(master)),
        "unique_video_ids": int(master["video_id"].nunique()),
        "countries": int(master["country"].nunique()),
        "date_min": str(master["first_trending"].min().date()),
        "date_max": str(master["first_trending"].max().date()),
        "by_country": audit_df[["country", "raw_rows", "duplicate_same_day", "error_or_removed"]].to_dict("records"),
        "null_rates_master": {c: round(float(master[c].isna().mean()), 6) for c in master.columns},
        "contract_passed": True,
    }
    (CFG.DATA / "quality_report.json").write_text(
        json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    # 同步写入单一结果入口，供作品集与图表引用
    CFG.RESULTS.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(CFG.RESULTS.read_text(encoding="utf-8")) if CFG.RESULTS.exists() else {}
    res["data_quality"] = quality
    CFG.RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    dictionary = pd.DataFrame([
        ("country", "国家代码", "维度"),
        ("video_id", "YouTube 视频 ID", "主键"),
        ("channel_title", "频道名", "维度"),
        ("category", "类目名称（由 category_id 映射）", "维度"),
        ("title", "视频标题", "文本"),
        ("first_trending / last_trending", "首次 / 末次上榜当地日期", "时间"),
        ("n_snapshots", "去重后上榜天数", "在榜"),
        ("days_on_trending", "在榜天数（含首末）", "在榜"),
        ("days_to_trend", "首次上榜日 − 发布当地日", "时间"),
        ("publish_local / publish_hour_local / publish_weekday_local", "代表时区下的发布时间/小时/星期", "时间"),
        ("publish_utc / publish_hour_utc / publish_weekday_utc", "原始 UTC 口径（对照用）", "时间"),
        ("peak_views", "在榜期间的最高观看量", "目标"),
        ("likes / dislikes / comment_count", "观看量峰值记录上的互动数", "互动"),
        ("tags / tags_count / title_length / description_length", "观看量峰值记录上的元数据", "文本"),
        ("comments_disabled / ratings_disabled", "评论/评分关闭标记", "平台开关"),
        ("log10_views", "log10(peak_views)", "目标变换"),
    ], columns=["column", "description", "group"])
    dictionary.to_csv(CFG.DATA / "data_dictionary.csv", index=False, encoding="utf-8-sig")

    print(f"[01] 原始记录 {quality['raw_snapshots']:,} → 同日去重 −{dedup:,} → 合并 "
          f"{n_before_filter:,} → 剔除 {sum(drops.values()):,} → 主表 {len(master):,} 行")
    print(f"[01] 剔除明细: {drops}")
    print(f"[01] 数据契约校验通过，唯一视频 {quality['unique_video_ids']:,}，"
          f"时间范围 {quality['date_min']} ~ {quality['date_max']}")
    return master


if __name__ == "__main__":
    build_master()
