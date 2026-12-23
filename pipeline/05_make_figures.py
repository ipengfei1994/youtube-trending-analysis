"""阶段 05｜生成报告图表与流程编号汇总拼图。

数据全部来自 results.json / outputs/tables，标题与注释只描述图中内容，不写判断性结论。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#D8DEE9",
    "axes.labelcolor": "#1E293B",
    "text.color": "#0F172A",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "grid.color": "#E8EDF5",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

NAVY, TEAL, AMBER, CORAL, SLATE = "#1E3A5F", "#0F8B8D", "#D97706", "#C2410C", "#64748B"
TAB, FIG = CFG.TABLES, CFG.FIGURES
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads(CFG.RESULTS.read_text(encoding="utf-8"))
INF, MOD, Q = R["inference"], R["modeling"], R["data_quality"]
CN = CFG.COUNTRY_NAMES
CAT_ZH = {
    "Shows": "节目", "Music": "音乐", "Comedy": "喜剧", "Science & Technology": "科学与科技",
    "Entertainment": "娱乐", "Sports": "体育", "Gaming": "游戏", "Film & Animation": "影视与动画",
    "Travel & Events": "旅行与活动", "Autos & Vehicles": "汽车与车辆", "News & Politics": "新闻与时政",
    "Howto & Style": "教程与时尚", "People & Blogs": "人物与博客", "Pets & Animals": "宠物与动物",
    "Education": "教育", "Unknown": "未分类",
}
zh_cat = lambda s: CAT_ZH.get(str(s), str(s))

FIGURES_META = []


def save(fig, name: str, title: str, caption: str) -> None:
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    FIGURES_META.append({"file": p.name, "title": title, "caption": caption})
    print(f"[05] {p.name} — {title}")


# ---------------------------------------------------------------- f02 集中度与排名
def f02():
    lz = pd.read_csv(TAB / "t01_lorenz.csv")
    cat = pd.read_csv(TAB / "t02_category_distribution.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    a1.plot(lz["population_pct"] * 100, lz["views_share"] * 100, color=NAVY, lw=2.4, label="实际累计份额")
    a1.plot([0, 100], [0, 100], "--", color=SLATE, lw=1.4, label="完全平等")
    a1.fill_between(lz["population_pct"] * 100, lz["views_share"] * 100,
                    lz["population_pct"] * 100, color=TEAL, alpha=0.12)
    d = INF["distribution"]
    a1.text(28, 76, f"Gini = {d['gini']:.3f}\nTop 1% 占 {d['top1_share']:.1%}\n均值 / 中位 = {d['mean_over_median']:.1f}×",
            fontsize=10, color=NAVY, bbox=dict(boxstyle="round,pad=0.5", fc="#F1F5F9", ec="#CBD5E1"))
    a1.set_xlabel("视频累计占比 (%)")
    a1.set_ylabel("观看量累计占比 (%)")
    a1.set_title("观看量洛伦兹曲线", fontsize=11, fontweight="bold", loc="left")
    a1.legend(frameon=False, loc="upper left")
    a1.grid(alpha=0.6)

    top = cat.head(9).iloc[::-1]
    y = np.arange(len(top))
    h = 0.27
    a2.barh(y + h, top["rank_mean"], height=h, color=AMBER, label="按均值排名")
    a2.barh(y, top["rank_median"], height=h, color=TEAL, label="按中位数排名")
    a2.set_yticks(y)
    a2.set_yticklabels([zh_cat(x) for x in top["category"]], fontsize=9.5)
    a2.invert_yaxis()
    a2.set_xlabel("排名（1 = 最高）")
    a2.set_title("品类排名：均值与中位数（前 9）", fontsize=11, fontweight="bold", loc="left")
    a2.legend(frameon=False, loc="lower right")
    a2.grid(axis="x", alpha=0.6)
    fig.tight_layout()
    save(fig, "f02_distribution", "观看量分布与品类排名",
         f"Gini {d['gini']:.3f}；Top1% 占 {d['top1_share']:.1%}；{INF['h1']['categories_flipping_rank']} 个品类排名变动 ≥3 位")


# ---------------------------------------------------------------- f03 增量解释力
def f03():
    lad = pd.read_csv(TAB / "t03_variance_ladder.csv")
    labels = ["截距", "+ 国家", "+ 品类", "+ 发布时段/星期", "+ 元数据与频道历史"]
    vals = lad["r2"].to_numpy()
    inc = lad["incremental_r2"].to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    a1.bar(labels, vals, color=[SLATE, "#7C93AE", NAVY, TEAL, AMBER], width=0.62)
    for i, v in enumerate(vals):
        a1.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold")
    a1.set_ylim(0, 0.65)
    a1.set_ylabel("R²（log10 峰值观看量）")
    a1.set_title("嵌套模型累计 R²", fontsize=11, fontweight="bold", loc="left")
    a1.grid(axis="y", alpha=0.6)
    a1.tick_params(axis="x", labelsize=8.5)

    inc_labels = ["国家", "品类|国家", "时段+星期|结构", "元数据|以上"]
    inc_vals = inc[1:]
    a2.bar(inc_labels, inc_vals, color=[NAVY, TEAL, CORAL, AMBER], width=0.6)
    for i, v in enumerate(inc_vals):
        a2.text(i, v + 0.008, f"{v:.4f}", ha="center", fontsize=9.5, fontweight="bold")
    a2.set_ylim(0, 0.40)
    a2.set_ylabel("增量 R²")
    a2.set_title("分组增量 R²", fontsize=11, fontweight="bold", loc="left")
    a2.grid(axis="y", alpha=0.6)
    a2.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    h2 = INF["h2"]["incremental"]
    save(fig, "f03_variance_ladder", "嵌套模型解释力",
         f"国家+品类 R²={h2['structure_total']:.4f}；时段+星期增量 {h2['time_given_structure']:.4f}")


# ---------------------------------------------------------------- f04 发布小时
def f04():
    raw = pd.read_csv(TAB / "t04_hour_raw.csv")
    adj = pd.read_csv(TAB / "t05_hour_cluster_adjusted.csv")
    h3 = INF["h3"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
    a1.plot(raw["publish_hour_local"], raw["mean"] - raw["mean"].mean(),
            "-o", color=CORAL, lw=2, ms=4, label="未调整组均值")
    a1.plot(adj["hour"], adj["coef_centered"], "-o", color=NAVY, lw=2, ms=4,
            label="控制品类、国家与频道聚类")
    a1.axhline(0, color=SLATE, lw=1)
    a1.set_xlabel("发布小时（当地时间）")
    a1.set_ylabel("log10 观看量相对中心")
    a1.set_title("发布小时：未调整与调整后对比", fontsize=11, fontweight="bold", loc="left")
    a1.legend(frameon=False)
    a1.grid(alpha=0.6)
    a1.set_xticks(range(0, 24, 3))

    labels = ["朴素差异\n(18–22 点 vs 其他)", f"层内匹配差异\n({h3['cem_strata']:,} 层)"]
    vals = [h3["cem_naive_evening_diff_log10"], h3["cem_matched_evening_diff_log10"]]
    a2.bar(labels, [abs(x) for x in vals], color=[CORAL, TEAL], width=0.5)
    for i, v in enumerate(vals):
        a2.text(i, abs(v) + 0.004, f"{v:+.3f} log10\n晚间低 {1 - 10**v:.1%}", ha="center", fontsize=10)
    a2.set_ylim(0, 0.145)
    a2.set_ylabel("晚间与其余时段的差异绝对值（log10）")
    a2.set_title("晚间发布的朴素差异与层内匹配差异", fontsize=11, fontweight="bold", loc="left")
    a2.grid(axis="y", alpha=0.6)
    fig.tight_layout()
    save(fig, "f04_hour_effect", "发布时间与观看量",
         f"小时极差 {h3['raw_hour_spread_log10']:.3f} → {h3['adjusted_hour_spread_log10']:.3f}；"
         f"晚间差异 {h3['cem_naive_evening_diff_log10']:.3f} → {h3['cem_matched_evening_diff_log10']:.3f}")


# ---------------------------------------------------------------- f05 标题与标签
def f05():
    t = pd.read_csv(TAB / "t07_title_length_bins.csv")
    order = ["<=30", "31-45", "46-60", "61-75", "76+"]
    t["title_len_bin"] = pd.Categorical(t["title_len_bin"], categories=order, ordered=True)
    t = t.sort_values("title_len_bin").reset_index(drop=True)
    g = pd.read_csv(TAB / "t08_tags_bins.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
    a1.bar(t["title_len_bin"], t["mean_log10"] - t["mean_log10"].mean(),
           color=SLATE, width=0.62)
    a1.axhline(0, color=NAVY, lw=1)
    a1.set_title("标题长度分箱与 log10 观看量均值", fontsize=11, fontweight="bold", loc="left")
    a1.set_xlabel("标题字符数")
    a1.set_ylabel("log10 观看量相对中心")
    a1.grid(axis="y", alpha=0.6)

    x = np.arange(len(g))
    a2.bar(x, g["median_views"] / 1000, color=TEAL, width=0.62)
    a2.set_xticks(x)
    a2.set_xticklabels(g["tag_bin"])
    for i, v in enumerate(g["median_views"] / 1000):
        a2.text(i, v + 2.5, f"{v:.0f}k", ha="center", fontsize=9)
    a2.set_ylim(0, 165)
    a2.set_xlabel("标签数量")
    a2.set_ylabel("观看量中位数（千）")
    a2.set_title("标签数量分箱与观看量中位数", fontsize=11, fontweight="bold", loc="left")
    a2.grid(axis="y", alpha=0.6)
    fig.tight_layout()
    h4, h5 = INF["h4"], INF["h5"]
    save(fig, "f05_title_tags", "标题长度与标签数量",
         f"标题长度 Spearman ρ={h4['spearman_all']:.4f}；标签 0 个中位 {h5['bins'][0]['median_views']/1e4:.2f} 万 → "
         f"20+ 个 {h5['bins'][-1]['median_views']/1e4:.2f} 万")


# ---------------------------------------------------------------- f06 分位数回归
def f06():
    qr = pd.read_csv(TAB / "t11_quantile_regression.csv")
    terms = ["channel_prior_lift", "tags_count_log", "title_length"]
    names = ["频道历史表现\n(+1 log10)", "log1p(标签数)\n(+1 单位)", "标题长度\n(+1 字符)"]
    m50 = [qr[(qr["quantile"] == .5) & (qr["term"] == t)]["coef"].iloc[0] for t in terms]
    m90 = [qr[(qr["quantile"] == .9) & (qr["term"] == t)]["coef"].iloc[0] for t in terms]
    p50 = [qr[(qr["quantile"] == .5) & (qr["term"] == t)]["p"].iloc[0] for t in terms]
    p90 = [qr[(qr["quantile"] == .9) & (qr["term"] == t)]["p"].iloc[0] for t in terms]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(3)
    w = 0.34
    a1.bar(x - w/2, m50, w, color=TEAL, label="中位数 (q=0.50)")
    a1.bar(x + w/2, m90, w, color=AMBER, label="90 分位 (q=0.90)")
    a1.set_xticks(x)
    a1.set_xticklabels(names, fontsize=9)
    a1.axhline(0, color=SLATE, lw=1)
    a1.set_ylabel("分位数回归系数（log10 观看量）")
    a1.set_title("分位数回归系数：q=0.50 与 q=0.90", fontsize=11, fontweight="bold", loc="left")
    a1.legend(frameon=False)
    a1.grid(axis="y", alpha=0.6)

    a2.axis("off")
    txt = ("回归系数与 p 值\n\n"
           f"· log1p(标签数)\n"
           f"  q=0.50: {m50[1]:+.4f} (p={p50[1]:.1e})\n"
           f"  q=0.90: {m90[1]:+.4f} (p={p90[1]:.2f})\n\n"
           f"· 标题长度\n"
           f"  q=0.50: {m50[2]:+.4f} (p={p50[2]:.2f})\n"
           f"  q=0.90: {m90[2]:+.4f} (p={p90[2]:.1e})\n\n"
           f"· 频道历史表现\n"
           f"  q=0.50: {m50[0]:+.2f}   q=0.90: {m90[0]:+.2f}")
    a2.text(0.02, 0.95, txt, va="top", fontsize=10, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.7", fc="#F8FAFC", ec="#CBD5E1"))
    fig.tight_layout()
    save(fig, "f06_quantile", "分位数回归系数",
         f"q=0.50 标签 {m50[1]:+.4f}、q=0.90 {m90[1]:+.4f}；抽样 40,000 行，固定随机种子")


# ---------------------------------------------------------------- f07 分组基线与消融
def f07():
    b = pd.read_csv(TAB / "t15_feature_group_baselines.csv")
    ab = pd.read_csv(TAB / "t19_ablation.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
    names = {"structure_only": "仅国家+品类", "time_only": "仅发布时间", "text_only": "仅文本元数据",
             "channel_only": "仅频道历史", "all_prepublish": "全部发布前特征"}
    group_cn = {"channel_history": "频道历史", "structure": "国家与品类",
                "text_metadata": "文本元数据", "time": "发布时间", "platform_flags": "平台标记"}
    b = b.iloc[::-1]
    a1.barh([names[x] for x in b["model_group"]], b["roc_auc"],
            color=[NAVY if x == "all_prepublish" else TEAL for x in b["model_group"]], height=0.6)
    a1.axvline(0.5, color=CORAL, ls="--", lw=1.2, label="随机 = 0.50")
    for i, v in enumerate(b["roc_auc"]):
        a1.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=9.5)
    a1.set_xlim(0.45, 1.0)
    a1.set_xlabel("测试集 ROC-AUC")
    a1.set_title("单组特征基线", fontsize=11, fontweight="bold", loc="left")
    a1.legend(frameon=False, loc="lower right")
    a1.grid(axis="x", alpha=0.6)

    ab = ab.iloc[::-1]
    a2.barh([group_cn.get(x, x) for x in ab["removed_group"]], ab["auc_drop"], color=AMBER, height=0.55)
    for i, v in enumerate(ab["auc_drop"]):
        a2.text(v + 0.003, i, f"{v:+.4f}", va="center", fontsize=9.5)
    a2.set_xlim(-0.012, 0.175)
    a2.set_xlabel("移除该组后 AUC 下降")
    a2.set_title("消融实验：移除特征组后的 AUC 变化", fontsize=11, fontweight="bold", loc="left")
    a2.grid(axis="x", alpha=0.6)
    fig.tight_layout()
    ch = ab.loc[ab.removed_group == "channel_history", "auc_drop"].iloc[0]
    tm = ab.loc[ab.removed_group == "time", "auc_drop"].iloc[0]
    tx = ab.loc[ab.removed_group == "text_metadata", "auc_drop"].iloc[0]
    save(fig, "f07_model_ablation", "分组基线与消融实验",
         f"全量 AUC {MOD['gbdt']['roc_auc']:.4f}；去频道历史 −{ch:.4f}；去发布时间 −{tm:.4f}；去文本 −{tx:.4f}")


# ---------------------------------------------------------------- f08 分国家 AUC
def f08():
    seg = pd.read_csv(TAB / "t18_auc_by_segment.csv")
    seg_c = seg[seg.dimension == "country"].sort_values("auc").copy()
    seg_c["label"] = seg_c["level"].map(CN).fillna(seg_c["level"])
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.barh(seg_c["label"], seg_c["auc"], color=TEAL, height=0.62)
    for i, v in enumerate(seg_c["auc"]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9.5)
    ax.axvline(MOD["gbdt"]["roc_auc"], color=NAVY, ls="--", lw=1.2,
               label=f"整体 {MOD['gbdt']['roc_auc']:.3f}")
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("测试集 ROC-AUC")
    ax.set_title("分国家测试集 AUC", fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.6)
    fig.tight_layout()
    save(fig, "f08_country_auc", "分国家测试集 AUC",
         f"整体 {MOD['gbdt']['roc_auc']:.4f}；各国 {seg_c['auc'].min():.3f}–{seg_c['auc'].max():.3f}")


# ---------------------------------------------------------------- f08b 概率校准
def f08b():
    cal = pd.read_csv(TAB / "t25_calibration_bins.csv")
    diag = R["modeling"]["diagnostics"]["calibration"]
    ece_raw = next(x["期望校准误差"] for x in diag if x["方法"] == "校准前（GBDT）")
    ece_platt = next(x["期望校准误差"] for x in diag if x["方法"] == "Platt 校准")
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.plot([0, 0.7], [0, 0.7], "--", color=SLATE, lw=1.2, label="完全一致")
    ax.plot(cal["校准前"], cal["实际比例"], "-o", color=CORAL, lw=2, ms=5,
            label=f"校准前 (ECE={ece_raw:.3f})")
    ax.plot(cal["Platt"], cal["实际比例"], "-o", color=NAVY, lw=2, ms=5,
            label=f"校准后 (ECE={ece_platt:.3f})")
    ax.set_xlim(0, 0.72)
    ax.set_ylim(0, 0.72)
    ax.set_xlabel("预测进入国家前 10% 的概率")
    ax.set_ylabel("实际进入国家前 10% 的比例")
    ax.set_title("概率校准：校准前与校准后", fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.6)
    fig.tight_layout()
    save(fig, "f08b_calibration", "概率校准前后对比",
         f"期望校准误差 {ece_raw:.4f} → {ece_platt:.4f}；AUC 保持 {MOD['gbdt']['roc_auc']:.4f}")


# ---------------------------------------------------------------- f09 互动率与在榜天数
def f09():
    dec = pd.read_csv(TAB / "t12_engagement_by_view_decile.csv")
    dur = pd.read_csv(TAB / "t13_duration_by_country.csv").copy()
    dur["label"] = dur["country"].map(CN).fillna(dur["country"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
    a1.plot(dec["views_decile"], dec["median_engagement_rate"] * 100, "-o", color=CORAL, lw=2, ms=5)
    a1.set_xlabel("观看量十分位（1 = 最低，10 = 最高）")
    a1.set_ylabel("互动率中位数 (%)")
    a1.set_title(f"观看量十分位与互动率中位数（ρ={INF['denominator_trap']['spearman_views_engagement_rate']:.2f}）",
                 fontsize=10.5, fontweight="bold", loc="left")
    a1.grid(alpha=0.6)

    dur = dur.sort_values("median_days")
    a2.barh(dur["label"], dur["median_days"], color=NAVY, height=0.6)
    a2.set_xlabel("在榜天数中位数")
    a2.set_title("各国在榜天数中位数", fontsize=10.5, fontweight="bold", loc="left")
    a2.grid(axis="x", alpha=0.6)
    fig.tight_layout()
    save(fig, "f09_trap_duration", "互动率与在榜天数",
         f"互动率以观看量为分母；在榜天数中位数 {INF['duration']['median_days']:.0f} 天，"
         f"{INF['duration']['share_1day']:.0%} 仅上榜 1 天")


# ---------------------------------------------------------------- f10 冷启动与时间漂移
def f10():
    cold = pd.read_csv(TAB / "t24_cold_start.csv")
    drift = pd.read_csv(TAB / "t22_time_drift.csv")
    monthly = drift[drift["时期"].str.match(r"^\d{4}-\d{2}$")].reset_index(drop=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2))
    x = np.arange(len(cold))
    a1.bar(x, cold["ROC-AUC"], color=[CORAL, "#7C93AE", TEAL, NAVY], width=0.6)
    for i, (v, n) in enumerate(zip(cold["ROC-AUC"], cold["样本量"])):
        a1.text(i, v + 0.012, f"{v:.3f}\n(n={n:,})", ha="center", fontsize=9)
    a1.set_xticks(x)
    a1.set_xticklabels(cold["频道历史"], fontsize=9.5)
    a1.set_ylim(0.5, 1.04)
    a1.set_ylabel("测试集 ROC-AUC")
    a1.set_title("按频道历史条数分组的模型表现", fontsize=11, fontweight="bold", loc="left")
    a1.grid(axis="y", alpha=0.6)

    a2.plot(monthly["时期"], monthly["头部比例"] * 100, "-o", color=NAVY, lw=2, ms=4)
    a2.axhline(10, color=SLATE, ls="--", lw=1.2, label="全体 10% 分位线")
    a2.set_ylabel("进入国家前 10% 的比例 (%)")
    a2.set_title("各月视频进入国家前 10% 的比例", fontsize=11, fontweight="bold", loc="left")
    a2.tick_params(axis="x", labelsize=8.5, rotation=30)
    a2.legend(frameon=False)
    a2.grid(axis="y", alpha=0.6)
    fig.tight_layout()
    save(fig, "f10_diagnostics", "冷启动与时间漂移",
         f"无频道历史 AUC {cold['ROC-AUC'].iloc[0]:.3f}（{cold['样本量'].iloc[0]:,} 条）；"
         f"头部比例由训练集 {drift['头部比例'].iloc[0]:.1%} 升至测试集 {drift['头部比例'].iloc[2]:.1%}")


# ---------------------------------------------------------------- 汇总拼图
def contact_sheet():
    cols, rows = 3, 4
    sheet = plt.figure(figsize=(18, 15.8), facecolor="#F8FAFC")
    sheet.text(0.03, 0.98, "YouTube Trending 数据分析 · 图表总览",
               fontsize=18, fontweight="bold", color=NAVY, transform=sheet.transFigure)
    for i, meta in enumerate(FIGURES_META):
        r, c = divmod(i, cols)
        x, y = 0.025 + c * 0.325, 0.705 - r * 0.232
        ax = sheet.add_axes([x, y, 0.305, 0.175])
        ax.imshow(plt.imread(FIG / meta["file"]))
        ax.axis("off")
        ax.set_title(f"{i+1:02d}  {meta['title']}", fontsize=10, fontweight="bold",
                     color=NAVY, loc="left", pad=3)
        sheet.text(x, y - 0.018, meta["caption"][:82], fontsize=8, color=SLATE,
                   transform=sheet.transFigure, va="top")
    p = FIG / "00_contact_sheet.png"
    sheet.savefig(p, dpi=150, facecolor="#F8FAFC")
    plt.close(sheet)
    print(f"[05] {p.name} — 图表总览 ({len(FIGURES_META)} 面板)")


def main():
    f02(); f03(); f04(); f05(); f06(); f07(); f08(); f08b(); f09(); f10()
    contact_sheet()
    (FIG / "figure_manifest.json").write_text(
        json.dumps(FIGURES_META, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
