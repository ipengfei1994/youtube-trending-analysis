"""阶段 02｜特征工程、特征分级与防泄漏标签构建。

核心原则：把每一个字段按「信息可得时点」显式分级，防止发布后信息泄漏进预测模型。

    pre_publish   : 发布时刻已知（国家、品类、标题/标签/描述、发布时刻、频道此前上榜历史）
    trending_only : 仅上榜后可知（在榜天数、发布到上榜延迟、跨国传播数、峰值互动率）
    target        : 目标与派生标签（国家内观看分位、Top10% 标签）

频道历史特征采用**严格按发布时间累计**的 prior 统计量（只用该频道此前已上榜的视频），
而不是随机切分下常见但会泄漏的「全样本频道均值」。此项是后续时间外验证可信的前提。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def build_features() -> pd.DataFrame:
    df = pd.read_parquet(CFG.DATA / "master.parquet")

    # ---- 频道标识（聚类稳健标准误的聚类单元：同一国家同一频道的多条视频相关）----
    df["channel_key"] = df["country"].astype(str) + "|" + df["channel_title"].astype(str)

    # ---- 文本与元数据特征（发布前已知）----
    title = df["title"].fillna("").astype(str)
    tags = df["tags"].fillna("").astype(str)

    df["title_word_count"] = title.str.split().str.len().astype("int32")
    df["title_upper_ratio"] = np.where(
        title.str.len() > 0,
        title.str.count(r"[A-Z]") / title.str.len().clip(lower=1), 0.0,
    )
    df["title_has_digit"] = title.str.contains(r"\d", regex=True).astype("int8")
    df["title_has_question"] = title.str.contains("?", regex=False).astype("int8")
    df["title_has_exclaim"] = title.str.contains(r"!", regex=False).astype("int8")
    df["title_has_bracket"] = title.str.contains(r"[\[\(]", regex=True).astype("int8")
    df["title_has_emoji"] = title.str.contains(EMOJI_RE).astype("int8")
    df["tags_char_length"] = tags.str.len().astype("int32")
    df["tags_count_log"] = np.log1p(df["tags_count"])
    df["desc_length_log"] = np.log1p(df["description_length"])

    # ---- 时间特征（发布前已知）----
    df["publish_month"] = df["publish_local"].dt.month.astype("int8")
    df["is_weekend"] = (df["publish_weekday_local"] >= 5).astype("int8")
    df["publish_hour_sin"] = np.sin(2 * np.pi * df["publish_hour_local"] / 24)
    df["publish_hour_cos"] = np.cos(2 * np.pi * df["publish_hour_local"] / 24)

    # ---- 频道历史结构特征（严格 time-safe：仅累计 publish_date_local 之前的记录）----
    df = df.sort_values(["country", "channel_title", "publish_date_local", "video_id"],
                        kind="mergesort").reset_index(drop=True)
    g_ch = df.groupby(["country", "channel_title"], sort=False)
    g_day = df.groupby(["country", "channel_title", "publish_date_local"], sort=False)
    # 同日发布的多条视频共享同一份「此前日期」的历史，消除同日排序带来的顺序依赖
    df["channel_prior_count"] = (g_ch.cumcount() - g_day.cumcount()).astype("int32")
    cum_sum = g_ch["log10_views"].cumsum() - g_day["log10_views"].cumsum()
    df["channel_prior_mean_log_views"] = np.where(
        df["channel_prior_count"] > 0,
        cum_sum / df["channel_prior_count"].replace(0, np.nan),
        np.nan,
    )
    df["channel_has_history"] = (df["channel_prior_count"] > 0).astype("int8")
    global_mean = float(df["log10_views"].mean())
    df["channel_prior_mean_log_views_filled"] = (
        df["channel_prior_mean_log_views"].fillna(global_mean)
    )
    # 频道累计历史表现对全局均值的偏离（结构代理，非因果）
    df["channel_prior_lift"] = df["channel_prior_mean_log_views_filled"] - global_mean

    # 频道总作品数（描述性用，包含同期/未来，故标记为 trending_only）
    df["channel_country_videos"] = g_ch["video_id"].transform("size").astype("int32")
    df["channel_global_videos"] = df.groupby("channel_title")["video_id"].transform("size").astype("int32")

    # ---- 上榜后才知道的上下文（严禁进入发布前预测模型）----
    df["n_countries_for_video"] = df.groupby("video_id")["country"].transform("nunique").astype("int8")
    df["like_rate"] = df["likes"] / df["peak_views"]
    df["dislike_rate"] = df["dislikes"] / df["peak_views"]
    df["comment_rate"] = df["comment_count"] / df["peak_views"]
    df["engagement_rate"] = df["like_rate"] + df["dislike_rate"] + df["comment_rate"]
    df["like_dislike_ratio"] = df["likes"] / df["dislikes"].replace(0, np.nan)

    # ---- 目标与分层标签 ----
    df["views_pct_in_country"] = df.groupby("country")["peak_views"].rank(pct=True)
    df["views_pct_global"] = df["peak_views"].rank(pct=True)
    df["top10_in_country"] = (df["views_pct_in_country"] >= 0.90).astype("int8")
    df["top10_global"] = (df["views_pct_global"] >= 0.90).astype("int8")
    df["tag_bin"] = pd.cut(df["tags_count"], bins=[-1, 0, 2, 5, 9, 14, 19, 1000],
                           labels=["0", "1-2", "3-5", "6-9", "10-14", "15-19", "20+"]).astype(str)
    df["title_len_bin"] = pd.cut(df["title_length"], bins=[0, 30, 45, 60, 75, 10000],
                                 labels=["<=30", "31-45", "46-60", "61-75", "76+"]).astype(str)
    df["days_to_trend_bin"] = pd.cut(df["days_to_trend"], bins=[-1, 0, 1, 3, 7, 30, 10000],
                                     labels=["0d", "1d", "2-3d", "4-7d", "8-30d", "30d+"]).astype(str)

    # 特征分级注册表（供建模阶段自动筛选，避免人工遗漏造成泄漏）
    PRE_PUBLISH = [
        "country", "category", "channel_key", "channel_prior_count",
        "channel_prior_mean_log_views_filled", "channel_has_history", "channel_prior_lift",
        "title_length", "title_word_count", "title_upper_ratio",
        "title_has_digit", "title_has_question", "title_has_exclaim",
        "title_has_bracket", "title_has_emoji",
        "tags_count", "tags_count_log", "tags_char_length",
        "description_length", "desc_length_log", "desc_has_url",
        "comments_disabled", "ratings_disabled",
        "publish_hour_local", "publish_weekday_local", "is_weekend",
        "publish_hour_sin", "publish_hour_cos", "publish_month",
    ]
    TRENDING_ONLY = [
        "channel_country_videos", "channel_global_videos", "n_countries_for_video",
        "days_on_trending", "days_to_trend", "n_snapshots", "like_rate", "dislike_rate",
        "comment_rate", "engagement_rate", "like_dislike_ratio",
    ]
    TARGETS = ["peak_views", "log10_views", "views_pct_in_country", "views_pct_global",
               "top10_in_country", "top10_global"]

    registry = []
    for col in df.columns:
        if col in PRE_PUBLISH:
            grp, usable = "pre_publish", True
        elif col in TRENDING_ONLY:
            grp, usable = "trending_only", False
        elif col in TARGETS:
            grp, usable = "target", False
        else:
            grp, usable = "identifier_or_time", False
        registry.append({"feature": col, "group": grp, "pre_publish_model_ready": usable})
    pd.DataFrame(registry).to_csv(CFG.DATA / "feature_registry.csv", index=False, encoding="utf-8-sig")

    # 断言：发布前特征不含任何目标或上榜后信息
    leak_terms = ("peak_views", "log10_views", "top10", "days_on", "days_to", "rate", "n_countries")
    bad = [c for c in PRE_PUBLISH if any(t in c for t in leak_terms)]
    assert not bad, f"发布前特征疑似泄漏: {bad}"

    df.to_parquet(CFG.DATA / "features.parquet", index=False)
    print(f"[02] 特征表 {len(df):,} 行 × {df.shape[1]} 列；"
          f"发布前可用特征 {len(PRE_PUBLISH)} 个，上榜后上下文 {len(TRENDING_ONLY)} 个")
    print(f"[02] 有频道历史的比例: {df['channel_has_history'].mean():.1%}；"
          f"频道内平均作品数: {df['channel_country_videos'].mean():.2f}")
    return df


if __name__ == "__main__":
    build_features()
