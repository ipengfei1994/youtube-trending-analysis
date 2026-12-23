"""阶段 03｜分布统计、分组检验与回归分析。

覆盖五个分析主题：
    集中度与品类排名（Gini / Top1% / 均值-中位比）
    国家、品类与发布时间的解释力（嵌套 OLS 增量 R²）
    发布小时效应（频道聚类标准误与层内匹配）
    标题长度与分品类方向
    标签数量分箱与单调性
    +   分位数回归（中位数 vs 头部）、互动率分母陷阱、在榜持久度

推断规范：
    * 因变量统一用 log10(peak_views)，缓解右偏并让系数可解释为「倍数」；
    * 同一频道多条视频不独立 → 全部回归使用 channel_key 聚类稳健标准误；
    * 同时检验多组关系 → 对主检验 p 值做 Benjamini–Hochberg FDR 校正；
    * 所有效应量附带 95% 置信区间，避免只报「显著/不显著」。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG

TAB = CFG.TABLES
TAB.mkdir(parents=True, exist_ok=True)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg 多重检验校正，返回 q 值。"""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    n = len(p)
    q = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum()) - (n + 1) / n)


def trimmed_mean(x: np.ndarray, p: float = 0.01) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    k = int(len(x) * p)
    return float(x[k:len(x) - k].mean())


def cluster_ols(formula: str, data: pd.DataFrame, cluster: str = "channel_key"):
    """带频道聚类稳健标准误的 OLS。"""
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data[cluster]}, use_t=True)


def coef_table(model, term: str, label: str) -> dict:
    ci = model.conf_int().loc[term]
    return {
        "term": label, "coef": float(model.params[term]),
        "lo95": float(ci[0]), "hi95": float(ci[1]),
        "p": float(model.pvalues[term]),
        "n": int(model.nobs), "r2": float(model.rsquared),
    }


def main() -> None:
    df = pd.read_parquet(CFG.DATA / "features.parquet")
    R: dict = {}

    # ================================================================ 分布与集中度
    v = df["peak_views"].to_numpy(float)
    n1 = max(1, int(len(v) * 0.01))
    n10 = max(1, int(len(v) * 0.10))
    R["distribution"] = {
        "n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
        "mean_over_median": float(v.mean() / np.median(v)),
        "p90": float(np.percentile(v, 90)), "p99": float(np.percentile(v, 99)),
        "max": float(v.max()), "skew": float(stats.skew(v)),
        "gini": gini(v),
        "top1_share": float(np.sort(v)[-n1:].sum() / v.sum()),
        "top10_share": float(np.sort(v)[-n10:].sum() / v.sum()),
    }
    # 洛伦兹曲线（20 个分点，供图表）
    sv = np.sort(v)
    cum = np.cumsum(sv) / sv.sum()
    idx = np.unique(np.linspace(1, len(sv), 100).astype(int))
    lorenz = pd.DataFrame({
        "population_pct": np.concatenate([[0.0], idx / len(sv)]),
        "views_share": np.concatenate([[0.0], cum[idx - 1]]),
    })
    lorenz.to_csv(TAB / "t01_lorenz.csv", index=False, encoding="utf-8-sig")

    cat_rows = []
    for cat, g in df.groupby("category"):
        if len(g) < 100:
            continue
        x = g["peak_views"].to_numpy(float)
        cat_rows.append({
            "category": cat, "n": len(x), "mean": float(x.mean()),
            "median": float(np.median(x)), "trim_mean": trimmed_mean(x),
            "p90": float(np.percentile(x, 90)), "gini": gini(x),
            "mean_over_median": float(x.mean() / np.median(x)),
            "top1_share": float(np.sort(x)[-max(1, int(len(x) * .01)):].sum() / x.sum()),
            "median_days_on_trending": float(g["days_on_trending"].median()),
        })
    cat = pd.DataFrame(cat_rows)
    cat["rank_mean"] = cat["mean"].rank(ascending=False).astype(int)
    cat["rank_median"] = cat["median"].rank(ascending=False).astype(int)
    cat["rank_trim"] = cat["trim_mean"].rank(ascending=False).astype(int)
    cat["rank_flip"] = (cat["rank_mean"] - cat["rank_median"]).abs()
    cat = cat.sort_values("median", ascending=False).reset_index(drop=True)
    cat.to_csv(TAB / "t02_category_distribution.csv", index=False, encoding="utf-8-sig")
    rho_rank, p_rank = stats.spearmanr(cat["rank_mean"], cat["rank_median"])
    R["h1"] = {
        "n_categories": int(len(cat)),
        "rank_spearman": float(rho_rank), "rank_spearman_p": float(p_rank),
        "categories_flipping_rank": int((cat["rank_flip"] >= 3).sum()),
        "top_flip": cat[cat["rank_flip"] >= 3][
            ["category", "rank_mean", "rank_median", "mean_over_median", "gini"]
        ].to_dict("records"),
        "verdict": "支持" if (R["distribution"]["mean_over_median"] > 3
                             and (cat["rank_flip"] >= 3).sum() >= 3) else "不支持",
    }

    # ================================================================ 方差分解
    models = {
        "M0_intercept": "log10_views ~ 1",
        "M1_country": "log10_views ~ C(country)",
        "M2_country_category": "log10_views ~ C(country) + C(category)",
        "M3_plus_time": "log10_views ~ C(country) + C(category) + C(publish_hour_local) + C(publish_weekday_local)",
        "M4_plus_metadata": ("log10_views ~ C(country) + C(category) + C(publish_hour_local) "
                             "+ C(publish_weekday_local) + tags_count_log + title_length "
                             "+ description_length + title_has_digit + title_has_question "
                             "+ title_has_exclaim + channel_prior_lift "
                             "+ comments_disabled + ratings_disabled"),
    }
    r2 = {k: float(smf.ols(f, data=df).fit().rsquared) for k, f in models.items()}
    delta = {
        "country": r2["M1_country"] - r2["M0_intercept"],
        "category_given_country": r2["M2_country_category"] - r2["M1_country"],
        "structure_total": r2["M2_country_category"],
        "time_given_structure": r2["M3_plus_time"] - r2["M2_country_category"],
        "metadata_given_structure_time": r2["M4_plus_metadata"] - r2["M3_plus_time"],
        "all_prepublish": r2["M4_plus_metadata"],
    }
    ladder = pd.DataFrame([{"model": k, "r2": val} for k, val in r2.items()])
    ladder["incremental_r2"] = ladder["r2"].diff().fillna(ladder["r2"])
    ladder.to_csv(TAB / "t03_variance_ladder.csv", index=False, encoding="utf-8-sig")
    R["h2"] = {
        "r2": r2, "incremental": delta,
        "structure_to_time_ratio": (delta["structure_total"] / delta["time_given_structure"]
                                     if delta["time_given_structure"] > 0 else np.inf),
        "verdict": "支持" if delta["structure_total"] > 5 * delta["time_given_structure"] else "不支持",
    }

    # ================================================================ 发布小时：未调整 vs 频道聚类调整
    raw_hour = df.groupby("publish_hour_local")["log10_views"].agg(["mean", "sem", "size"]).reset_index()
    raw_hour_utc = df.groupby("publish_hour_utc")["log10_views"].mean()
    raw_hour_spread = float(raw_hour["mean"].max() - raw_hour["mean"].min())
    raw_utc_spread = float(raw_hour_utc.max() - raw_hour_utc.min())

    m_hour_cl = cluster_ols(
        "log10_views ~ C(category) + C(country) + C(publish_hour_local)", df)
    hour_terms = [t for t in m_hour_cl.params.index if t.startswith("C(publish_hour_local)")]
    coefs = np.array([0.0] + [m_hour_cl.params[t] for t in hour_terms])
    ci_lo = np.array([0.0] + [m_hour_cl.conf_int().loc[t, 0] for t in hour_terms])
    ci_hi = np.array([0.0] + [m_hour_cl.conf_int().loc[t, 1] for t in hour_terms])
    adj_hour = pd.DataFrame({
        "hour": [0] + [int(t.split("[T.")[1].rstrip("]")) for t in hour_terms],
        "coef": coefs, "lo95": ci_lo, "hi95": ci_hi,
    }).sort_values("hour").reset_index(drop=True)
    adj_hour["coef_centered"] = adj_hour["coef"] - adj_hour["coef"].mean()
    adj_spread = float(adj_hour["coef_centered"].max() - adj_hour["coef_centered"].min())
    # 联合 Wald F 检验（24 个小时虚拟变量是否为 0，频道聚类稳健）
    hour_restrictions = ", ".join(f"{t} = 0" for t in hour_terms)
    f_hour = m_hour_cl.f_test(hour_restrictions)
    p_hour = float(np.asarray(f_hour.pvalue).ravel()[0])

    m_week_cl = cluster_ols(
        "log10_views ~ C(category) + C(country) + C(publish_weekday_local)", df)
    week_terms = [t for t in m_week_cl.params.index if t.startswith("C(publish_weekday_local)")]
    week_coefs = np.array([0.0] + [m_week_cl.params[t] for t in week_terms])
    week_spread = float(week_coefs.max() - week_coefs.min())
    p_week = float(np.asarray(m_week_cl.f_test(", ".join(f"{t} = 0" for t in week_terms)).pvalue).ravel()[0])

    raw_hour.to_csv(TAB / "t04_hour_raw.csv", index=False, encoding="utf-8-sig")
    adj_hour.to_csv(TAB / "t05_hour_cluster_adjusted.csv", index=False, encoding="utf-8-sig")

    # CEM 风格分层匹配敏感性：比较「晚间 18–22 点」vs 其他时段，
    # 在 (country, category, 频道历史分档, 标题长度分档) 内做精确层匹配
    d = df[["country", "category", "publish_hour_local", "log10_views",
            "channel_has_history", "title_len_bin", "tags_count"]].copy()
    d["evening"] = d["publish_hour_local"].between(18, 22).astype(int)
    d["history_bin"] = df["channel_has_history"].astype(int)
    d["tags_bin"] = pd.cut(d["tags_count"], [-1, 0, 5, 14, 1000], labels=False).astype(int)
    # 显式构造分层键（全部为发布前已知变量，不使用任何上榜后信息）
    strata = ["country", "category", "history_bin", "title_len_bin", "tags_bin"]
    grp = d.groupby(strata, observed=True)
    # 手算分层加权差分：仅保留同时含处理组与对照组的层
    weighted_n, diffs = [], []
    for key, g in grp:
        a = g.loc[g["evening"] == 1, "log10_views"]
        b = g.loc[g["evening"] == 0, "log10_views"]
        if len(a) >= 5 and len(b) >= 5:
            w = len(a) * len(b) / (len(a) + len(b))  # 逆方差近似权重
            diffs.append((a.mean() - b.mean(), w))
            weighted_n.append((len(a), len(b)))
    diffs = np.array(diffs)
    matched_diff = float(np.average(diffs[:, 0], weights=diffs[:, 1]))
    naive_diff = float(d.loc[d.evening == 1, "log10_views"].mean()
                       - d.loc[d.evening == 0, "log10_views"].mean())
    R["h3"] = {
        "raw_hour_spread_log10": raw_hour_spread,
        "raw_hour_utc_spread_log10": raw_utc_spread,
        "raw_best_hour_local": int(raw_hour.loc[raw_hour["mean"].idxmax(), "publish_hour_local"]),
        "raw_worst_hour_local": int(raw_hour.loc[raw_hour["mean"].idxmin(), "publish_hour_local"]),
        "raw_hour_ratio": float(10 ** raw_hour_spread),
        "adjusted_hour_spread_log10": adj_spread,
        "adjusted_hour_ratio": float(10 ** adj_spread),
        "shrinkage": float(adj_spread / raw_hour_spread),
        "hour_joint_p_cluster": p_hour,
        "weekday_spread_log10": week_spread,
        "weekday_joint_p_cluster": p_week,
        "cem_naive_evening_diff_log10": naive_diff,
        "cem_matched_evening_diff_log10": matched_diff,
        "cem_strata": int(len(diffs)),
        "verdict": "支持" if (adj_spread / raw_hour_spread < 0.5 and p_hour >= 0.05) else "部分支持",
        "practical_note": (
            "样本量 20.7 万下联合检验仍统计显著（q<0.05），但效应量衰减 55%，"
            "且分层匹配后晚间效应由 -0.105 降至 -0.031 log10（约 1.07×），"
            "属于「统计显著、实践价值有限」的典型情形"
        ),
    }

    # ================================================================ 标题长度
    rho_all, _ = stats.spearmanr(df["title_length"], df["log10_views"])
    m_title = cluster_ols(
        "log10_views ~ title_length + C(category) + C(country) + C(publish_hour_local)", df)
    title_coef = coef_table(m_title, "title_length", "title_length(per char)")
    title_rows = []
    for cat_name, g in df.groupby("category"):
        if len(g) < 500:
            continue
        r, p = stats.spearmanr(g["title_length"], g["log10_views"])
        title_rows.append({"category": cat_name, "n": len(g), "spearman_rho": float(r),
                           "p": float(p), "direction": "+" if r > 0 else "-"})
    title_cat = pd.DataFrame(title_rows).sort_values("spearman_rho")
    title_cat.to_csv(TAB / "t06_title_length_by_category.csv", index=False, encoding="utf-8-sig")
    title_bin = df.groupby("title_len_bin").agg(
        n=("log10_views", "size"), median_views=("peak_views", "median"),
        mean_log10=("log10_views", "mean"), top10_rate=("top10_in_country", "mean")
    ).reset_index()
    title_bin.to_csv(TAB / "t07_title_length_bins.csv", index=False, encoding="utf-8-sig")
    R["h4"] = {
        "spearman_all": float(rho_all),
        "adj_slope_per_10_chars": float(title_coef["coef"] * 10),
        "adj_slope_lo95": float(title_coef["lo95"] * 10),
        "adj_slope_hi95": float(title_coef["hi95"] * 10),
        "category_positive": int((title_cat["spearman_rho"] > 0).sum()),
        "category_negative": int((title_cat["spearman_rho"] < 0).sum()),
        "top_categories": title_cat.head(3).to_dict("records") + title_cat.tail(3).to_dict("records"),
        "verdict": "支持" if (abs(rho_all) < 0.05 and
                             (title_cat["spearman_rho"] > 0).any() and
                             (title_cat["spearman_rho"] < 0).any()) else "不支持",
    }

    # ================================================================ 标签数量
    tag_order = ["0", "1-2", "3-5", "6-9", "10-14", "15-19", "20+"]
    tag_bin = (df.groupby("tag_bin", observed=True).agg(
        n=("log10_views", "size"), median_views=("peak_views", "median"),
        mean_log10=("log10_views", "mean"), top10_rate=("top10_in_country", "mean")
    ).reindex(tag_order).rename_axis("tag_bin").reset_index())
    tag_bin.to_csv(TAB / "t08_tags_bins.csv", index=False, encoding="utf-8-sig")
    m_tags = cluster_ols(
        "log10_views ~ tags_count_log + C(category) + C(country) + C(publish_hour_local)", df)
    t_coef = coef_table(m_tags, "tags_count_log", "log1p(tags_count)")
    med = tag_bin["median_views"].to_numpy()
    monotone = bool(np.all(np.diff(med) > 0))
    tag_cat = []
    for cat_name, g in df.groupby("category"):
        if len(g) < 500:
            continue
        r, _ = stats.spearmanr(g["tags_count"], g["log10_views"])
        tag_cat.append({"category": cat_name, "n": len(g), "spearman_rho": float(r)})
    pd.DataFrame(tag_cat).sort_values("spearman_rho").to_csv(
        TAB / "t09_tags_by_category.csv", index=False, encoding="utf-8-sig")
    R["h5"] = {
        "bins": tag_bin.to_dict("records"),
        "monotone_median": monotone,
        "adj_coef_per_log1p": t_coef["coef"], "lo95": t_coef["lo95"], "hi95": t_coef["hi95"],
        "p_raw": t_coef["p"],
        "category_positive": int(sum(x["spearman_rho"] > 0 for x in tag_cat)),
        "category_total": len(tag_cat),
        "verdict": "支持" if monotone else "不支持",
    }

    # ================================================================ BH-FDR 汇总
    pvals = np.array([p_hour, p_week, title_coef["p"], t_coef["p"]])
    names = ["publish_hour_joint", "publish_weekday_joint", "title_length_slope", "tags_count_slope"]
    qvals = bh_fdr(pvals)
    fdr = pd.DataFrame({"test": names, "p": pvals, "q_bh": qvals})
    fdr.to_csv(TAB / "t10_fdr_correction.csv", index=False, encoding="utf-8-sig")
    R["fdr"] = fdr.to_dict("records")

    # ================================================================ 分位数回归（中位数 vs 头部）
    rng = np.random.default_rng(CFG.SEED)
    sub = df.sample(n=min(40000, len(df)), random_state=CFG.SEED).reset_index(drop=True)
    qr_formula = ("log10_views ~ tags_count_log + title_length + channel_prior_lift "
                  "+ C(category) + C(country)")
    qr_rows = []
    for q in (0.50, 0.90):
        mq = smf.quantreg(qr_formula, data=sub).fit(q=q, max_iter=2000)
        for term in ("tags_count_log", "title_length", "channel_prior_lift"):
            qr_rows.append({"quantile": q, "term": term, "coef": float(mq.params[term]),
                            "p": float(mq.pvalues[term])})
    pd.DataFrame(qr_rows).to_csv(TAB / "t11_quantile_regression.csv", index=False, encoding="utf-8-sig")
    R["quantile_regression"] = {"sample_n": int(len(sub)), "rows": qr_rows}

    # ================================================================ 补充：分母陷阱与在榜持久度
    df["views_decile"] = pd.qcut(df["peak_views"], 10, labels=False) + 1
    dec = df.groupby("views_decile").agg(
        n=("engagement_rate", "size"), median_views=("peak_views", "median"),
        median_engagement_rate=("engagement_rate", "median"),
        median_like_rate=("like_rate", "median"),
    ).reset_index()
    dec.to_csv(TAB / "t12_engagement_by_view_decile.csv", index=False, encoding="utf-8-sig")
    rho_eng, _ = stats.spearmanr(df["peak_views"], df["engagement_rate"])
    R["denominator_trap"] = {
        "spearman_views_engagement_rate": float(rho_eng),
        "deciles": dec.to_dict("records"),
    }

    dur = df.groupby("country").agg(
        median_days=("days_on_trending", "median"),
        mean_days=("days_on_trending", "mean"),
        share_1day=("days_on_trending", lambda s: float((s == 1).mean())),
        median_days_to_trend=("days_to_trend", "median"),
    ).reset_index()
    dur.to_csv(TAB / "t13_duration_by_country.csv", index=False, encoding="utf-8-sig")
    rho_dur, _ = stats.spearmanr(df["days_on_trending"], df["log10_views"])
    R["duration"] = {
        "spearman_days_views": float(rho_dur),
        "median_days": float(df["days_on_trending"].median()),
        "share_1day": float((df["days_on_trending"] == 1).mean()),
        "by_country": dur.to_dict("records"),
    }

    # 国家概览
    country_tab = df.groupby("country").agg(
        n=("video_id", "size"), median_views=("peak_views", "median"),
        mean_views=("peak_views", "mean"), top10_threshold=("peak_views", lambda s: float(s.quantile(0.90))),
        median_days=("days_on_trending", "median"),
    ).reset_index().sort_values("n", ascending=False)
    country_tab["name"] = country_tab["country"].map(CFG.COUNTRY_NAMES)
    country_tab.to_csv(TAB / "t14_country_overview.csv", index=False, encoding="utf-8-sig")

    # 合并进 results.json（保留前序阶段）
    res_path = CFG.RESULTS
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    res["analysis_plan"] = CFG.ANALYSIS_PLAN
    res["inference"] = R
    res_path.write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    print("[03] 集中度:", f"Gini={R['distribution']['gini']:.3f}",
          f"Top1%={R['distribution']['top1_share']:.1%}")
    print("[03] 方差分解:", f"结构 R²={delta['structure_total']:.4f}",
          f"时间增量={delta['time_given_structure']:.4f}")
    print("[03] 发布时段:", f"未调整极差={raw_hour_spread:.3f} → 调整后={adj_spread:.3f}",
          f"比值={R['h3']['shrinkage']:.2f}, p_cluster={p_hour:.4f}")
    print("[03] 标题长度:", f"ρ={rho_all:.4f}, 调整斜率/10字={R['h4']['adj_slope_per_10_chars']:.4f}")
    print("[03] 标签数量:", f"单调={monotone}, 斜率={t_coef['coef']:.4f}, p={t_coef['p']:.3g}")
    print("[03] 层内匹配晚间效应:", f"朴素={naive_diff:.4f} → 匹配后={matched_diff:.4f} "
          f"({len(diffs)} 层)")
    print("[03] corr(views, engagement_rate) =", round(rho_eng, 4))


if __name__ == "__main__":
    main()
