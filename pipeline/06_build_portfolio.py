"""阶段 06｜生成单文件数据分析报告并导出 PDF。

正文与附录的所有数字来自 results.json 与 outputs/tables，图表以 base64 内联。
"""
from __future__ import annotations

import base64
import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG

TAB, FIG, REP = CFG.TABLES, CFG.FIGURES, CFG.REPORT
PDF_NAME = "YouTube_Trending_数据分析报告.pdf"
AUTHOR_NAME, AUTHOR_EMAIL = CFG.AUTHOR_NAME, CFG.AUTHOR_EMAIL
SIGNATURE = " · ".join(x for x in (AUTHOR_NAME, AUTHOR_EMAIL) if x)
AUTHOR_BLOCK = (
    (f"<strong>{html.escape(AUTHOR_NAME)}</strong>" + ("<br>" if AUTHOR_EMAIL else "")) if AUTHOR_NAME else ""
) + ((html.escape(AUTHOR_EMAIL) + "<br>") if AUTHOR_EMAIL else "")
DOC_FOOT_LEFT = f"<span>{html.escape(SIGNATURE)}</span>" if SIGNATURE else ""
REP.mkdir(parents=True, exist_ok=True)
R = json.loads(CFG.RESULTS.read_text(encoding="utf-8"))
Q, INF, MOD = R["data_quality"], R["inference"], R["modeling"]
DIAG = MOD["diagnostics"]
CN = CFG.COUNTRY_NAMES

CAT_ZH = {
    "Shows": "节目", "Music": "音乐", "Comedy": "喜剧", "Science & Technology": "科学与科技",
    "Entertainment": "娱乐", "Sports": "体育", "Gaming": "游戏", "Film & Animation": "影视与动画",
    "Travel & Events": "旅行与活动", "Autos & Vehicles": "汽车与车辆", "News & Politics": "新闻与时政",
    "Howto & Style": "教程与时尚", "People & Blogs": "人物与博客", "Pets & Animals": "宠物与动物",
    "Education": "教育", "Unknown": "未分类",
}
BASE_CN = {
    "structure_only": "仅国家与品类", "time_only": "仅发布时间", "text_only": "仅文本元数据",
    "channel_only": "仅频道此前表现", "all_prepublish": "全部发布前特征（梯度提升树）",
}
GROUP_CN = {
    "channel_history": "频道此前表现", "structure": "国家与品类",
    "text_metadata": "文本元数据", "time": "发布时间", "platform_flags": "平台标记",
}
TERM_CN = {"channel_prior_lift": "频道此前表现", "tags_count_log": "log1p(标签数)",
           "title_length": "标题长度"}

# 目录条目：(锚点, 目录文字, 正文标题)；正文标题用于在 PDF 中定位页码
BODY_SECTIONS = [
    ("abstract", "摘要", "摘要"),
    ("scope", "一、分析范围与问题", "一、分析范围与问题"),
    ("data", "二、数据来源与清洗", "二、数据来源与清洗"),
    ("definitions", "三、指标定义与统计口径", "三、指标定义与统计口径"),
    ("distribution", "四、观看量分布与品类差异", "四、观看量分布与品类差异"),
    ("metadata", "五、发布时间、标题与标签", "五、发布时间、标题与标签"),
    ("model", "六、头部视频预测", "六、头部视频预测"),
    ("diagnostics", "七、时间稳定性、概率校准与冷启动", "七、时间稳定性、概率校准与冷启动"),
    ("checks", "八、指标口径核对", "八、指标口径核对"),
    ("pitfalls", "九、分析过程中的几个坑", "九、分析过程中的几个坑"),
    ("conclusion", "十、结论与局限", "十、结论与局限"),
]
APPENDIX_SECTIONS = [
    ("appendix-a", "附录 A  数据集与字段说明", "附录 A  数据集与字段说明"),
    ("appendix-b", "附录 B  处理方法与关键代码", "附录 B  处理方法与关键代码"),
    ("appendix-c", "附录 C  补充结果表", "附录 C  补充结果表"),
    ("appendix-d", "附录 D  复现说明与代码仓库", "附录 D  复现说明与代码仓库"),
]
# 图件：(锚点, 文件, 图题)；正文中的图题统一为「图 N  图题」
FIGS = [
    ("f01", "f02_distribution.png", "观看量洛伦兹曲线与品类排名"),
    ("f02", "f03_variance_ladder.png", "嵌套模型累计与增量决定系数"),
    ("f03", "f04_hour_effect.png", "发布小时未调整与调整后对比"),
    ("f04", "f05_title_tags.png", "标题长度与标签数量分箱"),
    ("f05", "f06_quantile.png", "分位数回归系数"),
    ("f06", "f07_model_ablation.png", "单组特征基线与消融实验"),
    ("f07", "f08_country_auc.png", "分国家测试集 AUC"),
    ("f08", "f08b_calibration.png", "概率校准前后对比"),
    ("f09", "f10_diagnostics.png", "按频道历史分层的表现与各月头部比例"),
    ("f10", "f09_trap_duration.png", "互动率与在榜天数"),
]
# 表题按正文出现顺序编号，与模板中的 @@Tnn@@ 一一对应
TABLES = [
    "数据清洗各步骤记录数", "字段分组与模型使用范围", "单组特征基线与对照模型",
    "三个时期的观看量与头部比例", "按频道此前上榜条数分层的表现",
    "10 个国家的源文件与所用时区", "原始字段字典", "中文类目与原始类目对照",
    "各阶段输入与产出", "关键参数一览", "各国观看量与在榜时长",
    "各品类观看量分布", "特征组消融与联合置换", "分位数回归系数",
    "概率校准结果", "仓库内容与用途",
]
FRONT_PAGES = 3  # 封面 1 页 + 目录 2 页


def fig_caption(i: int, title: str) -> str:
    return f"图 {i}  {title}"


def tab_caption(i: int, title: str) -> str:
    return f"表 {i}  {title}"


def tab_tag(i: int, title: str) -> str:
    return f'<div class="table-cap" id="tab-{i:02d}">{html.escape(tab_caption(i, title))}</div>'


def toc_entries(items: list[tuple[str, str, str]], pages: dict[str, int]) -> str:
    rows = []
    for anchor, label, _ in items:
        number = pages.get(anchor, 0)
        rows.append(f'    <li><a href="#{anchor}"><span class="t">{html.escape(label)}</span>'
                    f'<span class="d"></span><span class="p">{number}</span></a></li>')
    return "\n".join(rows)


def toc_figures(pages: dict[str, int]) -> str:
    rows = []
    for i, (anchor, _, title) in enumerate(FIGS, 1):
        number = pages.get(f"fig-{anchor}", 0)
        label = html.escape(fig_caption(i, title))
        rows.append(f'    <li><a href="#fig-{anchor}"><span class="t">{label}</span>'
                    f'<span class="d"></span><span class="p">{number}</span></a></li>')
    return "\n".join(rows)


def toc_tables(pages: dict[str, int]) -> str:
    rows = []
    for i, title in enumerate(TABLES, 1):
        number = pages.get(f"tab-{i:02d}", 0)
        label = html.escape(tab_caption(i, title))
        rows.append(f'    <li><a href="#tab-{i:02d}"><span class="t">{label}</span>'
                    f'<span class="d"></span><span class="p">{number}</span></a></li>')
    return "\n".join(rows)


PIPE = Path(__file__).resolve().parent


def _slice(rel: str, start: str, end: str) -> tuple[list[str], int, int]:
    lines = (PIPE / rel).read_text(encoding="utf-8").splitlines()
    i = next(k for k, line in enumerate(lines) if start in line)
    j = next(k for k in range(i, len(lines)) if end in lines[k])
    block = lines[i:j + 1]
    indents = [len(x) - len(x.lstrip()) for x in block if x.strip()]
    cut = min(indents) if indents else 0
    return [x[cut:] if len(x) >= cut else x for x in block], i + 1, j + 1


def snippet(*parts: tuple[str, str, str]) -> tuple[str, str]:
    """从 pipeline 源码截取连续片段，返回转义后的代码与出处说明。"""
    texts, spans = [], []
    for rel, start, end in parts:
        block, a, b = _slice(rel, start, end)
        texts.append("\n".join(block))
        spans.append((rel, a, b))
    code = html.escape("\n\n".join(texts))
    files = list(dict.fromkeys(r for r, _, _ in spans))
    ranges = "、".join(f"第 {a}–{b} 行" for _, a, b in spans)
    src = "pipeline/" + "、".join(files) + "，" + ranges
    return code, src


def b64(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((FIG / name).read_bytes()).decode("ascii")


def img_tag(name: str, caption: str, anchor: str = "") -> str:
    fig_id = f' id="{anchor}"' if anchor else ""
    return (f'<figure{fig_id}><img src="{b64(name)}" alt="{html.escape(caption)}" '
            f'loading="lazy" onclick="zoom(this)" title="点击放大">'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def table(headers: list[str], rows: list[list[str]], num_cols: list[int] | None = None,
          cls: str = "") -> str:
    num_cols = num_cols or []
    th = "".join(f'<th{" class=\"num\"" if j in num_cols else ""}>{html.escape(str(x))}</th>'
                 for j, x in enumerate(headers))
    body = []
    for r in rows:
        tds = "".join(
            f'<td{" class=\"num\"" if j in num_cols else ""}>{html.escape(str(v))}</td>'
            for j, v in enumerate(r))
        body.append(f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def df_table(df: pd.DataFrame, cols: list[str], headers: list[str],
             fmt: dict[str, str] | None = None, num_cols: list[str] | None = None) -> str:
    fmt = fmt or {}
    num_cols = num_cols or []
    rows = []
    for _, r in df.iterrows():
        row = []
        for c in cols:
            v = r[c]
            row.append(fmt[c].format(v) if c in fmt and pd.notna(v) else str(v))
        rows.append(row)
    idx = [i for i, c in enumerate(cols) if c in num_cols]
    return table(headers, rows, idx)


def build_html(pages: dict[str, int] | None = None) -> str:
    pages = pages or {}
    d, h1, h2, h3, h4, h5 = (INF["distribution"], INF["h1"], INF["h2"],
                             INF["h3"], INF["h4"], INF["h5"])
    gb, lr = MOD["gbdt"], MOD["logistic"]
    fdr = pd.read_csv(TAB / "t10_fdr_correction.csv")
    qr = pd.read_csv(TAB / "t11_quantile_regression.csv")
    cat = pd.read_csv(TAB / "t02_category_distribution.csv")
    country = pd.read_csv(TAB / "t14_country_overview.csv")
    base = pd.read_csv(TAB / "t15_feature_group_baselines.csv")
    abl = pd.read_csv(TAB / "t19_ablation.csv")
    perm = pd.read_csv(TAB / "t20_group_permutation.csv")
    seg = pd.read_csv(TAB / "t18_auc_by_segment.csv")
    seg_c = seg[seg.dimension == "country"]

    q_bh = lambda t: float(fdr.loc[fdr.test == t, "q_bh"].iloc[0])
    qr_c = lambda q, t: float(qr[(qr["quantile"] == q) & (qr["term"] == t)]["coef"].iloc[0])
    qr_p = lambda q, t: float(qr[(qr["quantile"] == q) & (qr["term"] == t)]["p"].iloc[0])
    cal_raw = next(x for x in DIAG["calibration"] if x["方法"] == "校准前（GBDT）")
    cal_platt = next(x for x in DIAG["calibration"] if x["方法"] == "Platt 校准")
    drift = DIAG["drift"][:3]
    cold = DIAG["cold_start"]

    # ---------------- 正文表
    clean = pd.DataFrame([
        ["原始每日榜单记录", f"{Q['raw_snapshots']:,}", "10 国 CSV，2017-11 至 2018-06"],
        ["同日重复剔除", f"{Q['raw_snapshots'] - Q['duplicate_same_day_removed']:,}",
         f"剔除 {Q['duplicate_same_day_removed']:,} 条同日重复"],
        ["按国家与视频合并", f"{Q['video_country_groups_before_filter']:,}",
         "其余字段取观看量最高那条记录"],
        ["规则过滤后主表", f"{Q['master_rows']:,}",
         f"剔除 {sum(Q['excluded'].values()):,} 条无效记录"],
    ])
    clean_table = table(["步骤", "记录数", "说明"], clean.values.tolist(), [1])

    feat_table = table(
        ["分组", "包含内容", "是否进入预测模型"],
        [["发布前", "国家、品类、标题与标签文本特征、发布小时与星期、频道此前上榜表现", "是"],
         ["上榜后", "在榜天数、上榜延迟、跨国上榜数、互动率、频道累计作品数", "否"],
         ["结果相关", "观看量（最高值）、国家内观看分位、国家内前 10% 标记", "否"]])

    drift_table = table(
        ["时期", "记录数", "超过门槛的比例", "观看量中位数", "观看量均值"],
        [[x["时期"], f"{x['样本量']:,}", f"{x['头部比例']:.1%}",
          f"{x['观看量中位数']:,.0f}", f"{x['观看量均值']:,.0f}"] for x in drift],
        [1, 2, 3, 4])

    cold_table = table(
        ["频道此前上榜条数", "记录数", "超过门槛的比例", "ROC-AUC", "PR-AUC", "Brier"],
        [[x["频道历史"], f"{x['样本量']:,}", f"{x['头部比例']:.1%}",
          f"{x['ROC-AUC']:.4f}", f"{x['PR-AUC']:.4f}", f"{x['Brier']:.4f}"] for x in cold],
        [1, 2, 3, 4, 5])

    base_tbl = base.copy()
    base_tbl["特征组"] = base_tbl["model_group"].map(BASE_CN).fillna(base_tbl["model_group"])
    base_rows = [[r["特征组"], f"{r['roc_auc']:.4f}", f"{r['pr_auc']:.4f}", f"{r['brier']:.4f}"]
                 for _, r in base_tbl.iterrows()]
    base_rows.append(["全部发布前特征（逻辑回归）", f"{lr['roc_auc']:.4f}",
                      f"{lr['pr_auc']:.4f}", f"{lr['brier']:.4f}"])
    base_table = table(["特征组", "ROC-AUC", "PR-AUC", "Brier 分数"], base_rows, [1, 2, 3])

    # ---------------- 附录表
    country_tbl = country.copy()
    country_tbl["国家"] = country_tbl["country"].map(CN).fillna(country_tbl["country"])
    country_table = df_table(
        country_tbl.sort_values("median_views", ascending=False),
        ["国家", "n", "median_views", "mean_views", "top10_threshold", "median_days"],
        ["国家", "记录数", "观看量中位数", "观看量均值", "前 10% 门槛", "在榜天数中位"],
        fmt={"n": "{:,.0f}", "median_views": "{:,.0f}", "mean_views": "{:,.0f}",
             "top10_threshold": "{:,.0f}", "median_days": "{:.0f}"},
        num_cols=["n", "median_views", "mean_views", "top10_threshold", "median_days"])

    cat["品类"] = cat["category"].map(CAT_ZH).fillna(cat["category"])
    cat_table = df_table(
        cat.sort_values("median", ascending=False),
        ["品类", "n", "median", "mean", "p90", "gini", "mean_over_median"],
        ["品类", "记录数", "观看量中位数", "观看量均值", "前 10% 门槛", "基尼系数", "均值/中位"],
        fmt={"n": "{:,.0f}", "median": "{:,.0f}", "mean": "{:,.0f}",
             "p90": "{:,.0f}", "gini": "{:.3f}", "mean_over_median": "{:.2f}"},
        num_cols=["n", "median", "mean", "p90", "gini", "mean_over_median"])

    cat_map_table = table(["中文名称", "数据集原始类目名称"],
                          [[zh, en] for en, zh in CAT_ZH.items()])

    abl_perm = abl.merge(perm, left_on="removed_group", right_on="group")
    abl_perm["移除特征组"] = abl_perm["removed_group"].map(GROUP_CN)
    abl_perm = abl_perm.sort_values("auc_drop", ascending=False)
    abl_table = table(
        ["移除特征组", "列数", "移除后 AUC", "AUC 下降", "打乱该组后 AUC 下降（5 次均值）"],
        [[r["移除特征组"], str(r["n_removed_cols"]), f"{r['auc_without']:.4f}",
          f"{r['auc_drop']:+.4f}", f"{r['auc_drop_mean']:+.4f}"] for _, r in abl_perm.iterrows()],
        [1, 2, 3, 4])

    qr_rows = [[f"{r['quantile']:.2f}", TERM_CN.get(r["term"], r["term"]),
                f"{r['coef']:+.4f}",
                f"{r['p']:.2g}" if r["p"] >= 1e-4 else
                ("< 1e-15" if r["p"] == 0 else f"{r['p']:.1e}")]
               for _, r in qr.iterrows()]
    qr_table = table(["分位", "变量", "系数（log10 观看量）", "p 值"], qr_rows, [2, 3])

    cal_table = table(
        ["方法", "平均预测概率", "实际头部比例", "Brier 分数", "对数损失", "期望校准误差"],
        [[x["方法"], f"{x['平均预测概率']:.1%}", f"{x['实际头部比例']:.1%}",
          f"{x['Brier']:.4f}", f"{x['对数损失']:.4f}", f"{x['期望校准误差']:.4f}"]
         for x in DIAG["calibration"]],
        [1, 2, 3, 4, 5])

    dict_table = table(
        ["字段（原始名）", "含义"],
        [["video_id", "视频标识符"], ["channel_title", "频道名称"],
         ["category_id / category", "类目编号与类目名称"], ["trending_date", "上榜日期（当地日期格式）"],
         ["publish_time", "发布时间（原始为 UTC）"], ["views", "抓取时点累计观看量"],
         ["likes / dislikes / comment_count", "点赞、点踩与评论数"],
         ["comments_disabled / ratings_disabled / video_error_or_removed", "评论关闭、评分关闭、视频已删除标记"],
         ["tags", "视频标签列表"], ["title / description", "标题与简介"]])

    # ---------------- 附录新增表
    src_table = table(
        ["国家", "代码", "数据文件", "所用时区"],
        [[CFG.COUNTRY_NAMES[c], c, f"{c}videos.csv / {c}_category_id.json", CFG.TIMEZONES[c]]
         for c in CFG.COUNTRIES])

    flow_table = table(
        ["阶段", "脚本", "主要产出"],
        [["01 读取与校验", "pipeline/01_ingest_and_contract.py",
          "主表 master.parquet、数据校验报告 quality_report.json、字段字典"],
         ["02 特征构造", "pipeline/02_feature_engineering.py",
          "特征表 features.parquet、特征登记表 feature_registry.csv"],
         ["03 分布与推断", "pipeline/03_eda_and_inference.py", "t01–t14 统计表与推断结果"],
         ["04 预测建模", "pipeline/04_modeling.py", "t15–t21 模型指标、特征组消融与置换结果"],
         ["04b 稳定性诊断", "pipeline/04b_diagnostics.py", "t22–t25 时间漂移、概率校准与冷启动"],
         ["05 图表", "pipeline/05_make_figures.py", "报告全部图件与图件清单"],
         ["06 报告", "pipeline/06_build_portfolio.py", "report/index.html 与 PDF"]],
        cls="kv")

    param_table = table(
        ["项目", "取值"],
        [["分析单元", "国家与视频的组合（字段 country、video_id）"],
         ["目标定义", "观看量不低于所在国家的 90 分位（字段 top10_in_country）"],
         ["时间切分", "训练 < 2018-03-01；验证 2018-03-01 至 2018-04-30；测试 ≥ 2018-05-01"],
         ["样本量", f"训练 {MOD['split']['train']:,} / 验证 {MOD['split']['val']:,} / 测试 {MOD['split']['test']:,}"],
         ["主模型", "HistGradientBoostingClassifier：max_iter 260、learning_rate 0.06、"
                    "max_leaf_nodes 31、min_samples_leaf 60、L2 1.0、早停（12% 验证，15 轮无改善）"],
         ["对照模型", "StandardScaler + LogisticRegression(max_iter 600, L2 C=0.5)"],
         ["输入特征", "发布前 54 列（含 14 个文本统计字段）；无 TF-IDF / 词嵌入 / 目标编码"],
         ["随机种子", "42；置换重要性在 25,000 行测试子样本上每组打乱 5 次"],
         ["分位数回归", "40,000 行固定种子子样本，q = 0.50 与 0.90；另以种子 7、2024 及 80,000 行做敏感性检查"],
         ["统计推断", "Benjamini–Hochberg 多重比较校正；标准误按国家与频道名称聚类稳健"],
         ["概率校准", "验证集拟合 Platt 缩放，测试集评估；保序回归对照的期望校准误差 0.0067，Platt 为 0.0066"]],
        cls="kv")

    repo_table = table(
        ["路径", "内容"],
        [["config.py", "路径、国家时区、切分日期、随机种子与统计口径参数"],
         ["run_all.py", "一键执行全部阶段，可用 --step 重跑单个阶段"],
         ["pipeline/", "01–06 阶段脚本、稳定性诊断脚本与报告模板"],
         ["analysis.ipynb", "从原始数据开始逐格执行的全流程代码（已清空运行输出）"],
         ["explore.py", "按国家、品类、日期筛选的交互探索页面（Streamlit + Plotly）"],
         ["requirements.txt", "依赖清单，Python 3.13"],
         ["data/、outputs/、report/", "空目录占位；本地运行后依次生成中间表、25 张统计表、10 张图件、results.json 与报告，不纳入仓库"]],
        cls="kv")

    code_specs = {
        "CLEAN": [("01_ingest_and_contract.py", "# 同日重复：保留观看量最高的记录", ").reset_index()")],
        "HISTORY": [("02_feature_engineering.py", "g_ch = df.groupby", 'df["channel_prior_lift"] = ')],
        "LEAK": [("02_feature_engineering.py", "leak_terms = (", "assert not bad")],
        "STATS": [("03_eda_and_inference.py", "def cluster_ols", "use_t=True)"),
                  ("03_eda_and_inference.py", 'strata = ["country"', "matched_diff = float")],
        "SPLIT": [("04_modeling.py", "cut_val = pd.Timestamp", 'te["top10_in_country"].to_numpy(int))'),
                  ("04_modeling.py", "def fit_gb(X, y):", "random_state=CFG.SEED)")],
        "CAL": [("04b_diagnostics.py", "eps = 1e-6", "p_platt = platt")],
    }

    K = {
        "DATE_MIN": Q["date_min"], "DATE_MAX": Q["date_max"],
        "RAW": f"{Q['raw_snapshots']:,}", "MASTER": f"{Q['master_rows']:,}",
        "UNIQUE": f"{Q['unique_video_ids']:,}", "COUNTRIES": str(Q["countries"]),
        "GINI": f"{d['gini']:.3f}", "TOP1": f"{d['top1_share']:.1%}",
        "MOM": f"{d['mean_over_median']:.1f}", "FLIP": str(h1["categories_flipping_rank"]),
        "COUNTRY_R2": f"{h2['incremental']['country']:.4f}",
        "STRUCT_R2": f"{h2['incremental']['structure_total']:.4f}",
        "TIME_R2": f"{h2['incremental']['time_given_structure']:.4f}",
        "MUSIC_MOM": f"{cat.loc[cat.category == 'Music', 'mean_over_median'].iloc[0]:.1f}",
        "MUSIC_GINI": f"{cat.loc[cat.category == 'Music', 'gini'].iloc[0]:.2f}",
        "SHOWS_MED": f"{cat.loc[cat.category == 'Shows', 'median'].iloc[0]/1e4:.1f} 万",
        "SHOWS_GINI": f"{cat.loc[cat.category == 'Shows', 'gini'].iloc[0]:.2f}",
        "HOUR_RAW": f"{h3['raw_hour_spread_log10']:.3f}",
        "HOUR_RAW_RATIO": f"{h3['raw_hour_ratio']:.2f}",
        "HOUR_ADJ": f"{h3['adjusted_hour_spread_log10']:.3f}",
        "HOUR_ADJ_RATIO": f"{h3['adjusted_hour_ratio']:.2f}",
        "HOUR_Q": f"{q_bh('publish_hour_joint'):.1e}",
        "STRATA": f"{h3['cem_strata']:,}",
        "CEM_NAIVE": f"{1 - 10**h3['cem_naive_evening_diff_log10']:.1%}",
        "CEM": f"{1 - 10**h3['cem_matched_evening_diff_log10']:.1%}",
        "TITLE_RHO": f"{h4['spearman_all']:.4f}",
        "TITLE_SLOPE": f"{h4['adj_slope_per_10_chars']:+.4f}",
        "TITLE_LO": f"{h4['adj_slope_lo95']:+.4f}", "TITLE_HI": f"{h4['adj_slope_hi95']:+.4f}",
        "TITLE_Q": f"{q_bh('title_length_slope'):.2f}",
        "TITLE_POS": str(h4["category_positive"]), "TITLE_NEG": str(h4["category_negative"]),
        "TAG0_MED": f"{h5['bins'][0]['median_views']/1e4:.2f} 万",
        "TAG20_MED": f"{h5['bins'][-1]['median_views']/1e4:.2f} 万",
        "TAGS_SLOPE": f"{h5['adj_coef_per_log1p']:+.4f}",
        "TAGS_LO": f"{h5['lo95']:.4f}", "TAGS_HI": f"{h5['hi95']:.4f}",
        "TAGS_Q": f"{q_bh('tags_count_slope'):.1e}",
        "Q50_TAG": f"{qr_c(.5, 'tags_count_log'):+.4f}",
        "Q90_TAG": f"{qr_c(.9, 'tags_count_log'):+.4f}",
        "Q50_TAG_P": f"{qr_p(.5, 'tags_count_log'):.1e}",
        "Q90_TAG_P": f"{qr_p(.9, 'tags_count_log'):.2f}",
        "Q50_TITLE_P": f"{qr_p(.5, 'title_length'):.2f}",
        "Q90_TITLE": f"{qr_c(.9, 'title_length'):+.4f}",
        "Q90_TITLE_P": f"{qr_p(.9, 'title_length'):.1e}",
        "Q50_CH": f"{qr_c(.5, 'channel_prior_lift'):.2f}",
        "Q90_CH": f"{qr_c(.9, 'channel_prior_lift'):.2f}",
        "TRAIN": f"{MOD['split']['train']:,}", "VAL": f"{MOD['split']['val']:,}",
        "TEST": f"{MOD['split']['test']:,}", "BASE_RATE": f"{gb['base_rate']:.1%}",
        "AUC": f"{gb['roc_auc']:.4f}", "PRAUC": f"{gb['pr_auc']:.4f}",
        "BRIER": f"{gb['brier']:.4f}", "LIFT": f"{gb['top10_lift']:.2f}",
        "LR_AUC": f"{lr['roc_auc']:.4f}", "R2": f"{MOD['regression']['gbdt_r2']:.4f}",
        "MAE": f"{MOD['regression']['gbdt_mae_log10']:.3f}",
        "MAE_BASE": f"{MOD['regression']['baseline_constant_mae_log10']:.3f}",
        "DROP_CH": f"{abl.loc[abl.removed_group == 'channel_history', 'auc_drop'].iloc[0]:.4f}",
        "DROP_STRUCT": f"{abl.loc[abl.removed_group == 'structure', 'auc_drop'].iloc[0]:.4f}",
        "DROP_TIME": f"{abl.loc[abl.removed_group == 'time', 'auc_drop'].iloc[0]:.4f}",
        "DROP_TXT": f"{abl.loc[abl.removed_group == 'text_metadata', 'auc_drop'].iloc[0]:.4f}",
        "SEG_LO": f"{seg_c['auc'].min():.3f}", "SEG_HI": f"{seg_c['auc'].max():.3f}",
        "US_AUC": f"{seg_c.loc[seg_c.level == 'US', 'auc'].iloc[0]:.3f}",
        "US_N": f"{int(seg_c.loc[seg_c.level == 'US', 'n'].iloc[0]):,}",
        "US_BASE": f"{seg_c.loc[seg_c.level == 'US', 'base_rate'].iloc[0]:.1%}",
        "DRIFT_TRAIN": f"{drift[0]['头部比例']:.1%}", "DRIFT_VAL": f"{drift[1]['头部比例']:.1%}",
        "DRIFT_TEST": f"{drift[2]['头部比例']:.1%}",
        "DRIFT_MED_TRAIN": f"{drift[0]['观看量中位数']/1e4:.1f} 万",
        "DRIFT_MED_TEST": f"{drift[2]['观看量中位数']/1e4:.1f} 万",
        "PRED_RAW": f"{cal_raw['平均预测概率']:.1%}",
        "ECE_RAW": f"{cal_raw['期望校准误差']:.4f}",
        "ECE_PLATT": f"{cal_platt['期望校准误差']:.4f}",
        "PRED_PLATT": f"{cal_platt['平均预测概率']:.1%}",
        "BRIER_PLATT": f"{cal_platt['Brier']:.4f}",
        "LOGLOSS_RAW": f"{cal_raw['对数损失']:.4f}",
        "LOGLOSS_PLATT": f"{cal_platt['对数损失']:.4f}",
        "COLD_N": f"{cold[0]['样本量']:,}", "COLD_SHARE": f"{cold[0]['样本量']/MOD['split']['test']:.1%}",
        "COLD_BASE": f"{cold[0]['头部比例']:.1%}", "COLD_AUC": f"{cold[0]['ROC-AUC']:.3f}",
        "HOT_AUC": f"{cold[-1]['ROC-AUC']:.3f}",
        "ENG_RHO": f"{INF['denominator_trap']['spearman_views_engagement_rate']:.3f}",
        "DUR_MED": f"{INF['duration']['median_days']:.0f}",
        "DUR_1D": f"{INF['duration']['share_1day']:.1%}",
        "EXCLUDED": str(sum(Q["excluded"].values())),
    }
    subs = {f"@@{k}@@": v for k, v in K.items()}
    subs.update({
        "@@CLEAN_TABLE@@": clean_table, "@@FEAT_TABLE@@": feat_table,
        "@@DRIFT_TABLE@@": drift_table, "@@COLD_TABLE@@": cold_table,
        "@@BASE_TABLE@@": base_table, "@@COUNTRY_TABLE@@": country_table,
        "@@CAT_TABLE@@": cat_table, "@@CAT_MAP_TABLE@@": cat_map_table,
        "@@ABL_TABLE@@": abl_table, "@@QR_TABLE@@": qr_table,
        "@@CAL_TABLE@@": cal_table, "@@DICT_TABLE@@": dict_table,
        "@@SRC_TABLE@@": src_table, "@@FLOW_TABLE@@": flow_table,
        "@@PARAM_TABLE@@": param_table, "@@REPO_TABLE@@": repo_table,
        "@@AUTHOR_BLOCK@@": AUTHOR_BLOCK, "@@DOC_FOOT_LEFT@@": DOC_FOOT_LEFT,
        "@@TOC_BODY@@": toc_entries(BODY_SECTIONS, pages),
        "@@TOC_APPENDIX@@": toc_entries(APPENDIX_SECTIONS, pages),
        "@@TOC_FIGS@@": toc_figures(pages),
        "@@TOC_TABLES@@": toc_tables(pages),
    })
    for i, title in enumerate(TABLES, 1):
        subs[f"@@T{i:02d}@@"] = tab_tag(i, title)
    for i, (anchor, fname, title) in enumerate(FIGS, 1):
        subs[f"@@F{i:02d}@@"] = img_tag(fname, fig_caption(i, title), anchor=f"fig-{anchor}")
    for key, parts in code_specs.items():
        code, src = snippet(*parts)
        subs[f"@@CODE_{key}@@"] = code
        subs[f"@@SRC_{key}@@"] = src

    tpl = (Path(__file__).parent / "portfolio_template.html").read_text(encoding="utf-8")
    for k, val in subs.items():
        tpl = tpl.replace(k, val)
    left = re.findall(r"@@[A-Z0-9_]+@@", tpl)
    if left:
        raise ValueError(f"模板未替换占位符: {sorted(set(left))}")
    return tpl


def _browser() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    return next((p for p in candidates if p.exists()), None)


def print_pdf(html_path: Path, out_pdf: Path) -> None:
    """用 Chrome/Edge 无头打印 HTML 为 PDF（不含页脚）。"""
    browser = _browser()
    if browser is None:
        raise RuntimeError("未找到 Chrome/Edge")
    with tempfile.TemporaryDirectory(prefix="yt_report_") as tmp:
        cmd = [
            str(browser), "--headless=new", "--disable-gpu", "--no-sandbox",
            f"--user-data-dir={tmp}", "--no-pdf-header-footer",
            "--print-to-pdf-no-header", "--run-all-compositor-stages-before-draw",
            f"--print-to-pdf={out_pdf}", html_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not out_pdf.exists():
            raise RuntimeError(f"PDF 打印失败: {proc.stderr[-1000:]}")


def locate_pages(pdf_path: Path) -> dict[str, int]:
    """在打印出的 PDF 中定位各节与各图的起始页，用于生成目录页码。"""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages_text = [re.sub(r"\s+", "", page.extract_text() or "") for page in reader.pages]
    targets = [(a, h) for a, _, h in BODY_SECTIONS + APPENDIX_SECTIONS]
    targets += [(f"fig-{a}", fig_caption(i, t)) for i, (a, _, t) in enumerate(FIGS, 1)]
    targets += [(f"tab-{i:02d}", tab_caption(i, t)) for i, t in enumerate(TABLES, 1)]
    found: dict[str, int] = {}
    for anchor, heading in targets:
        needle = re.sub(r"\s+", "", heading)
        for idx, text in enumerate(pages_text):
            if idx < FRONT_PAGES:  # 跳过封面与目录页
                continue
            if needle in text:
                found[anchor] = idx + 1
                break
        else:
            raise ValueError(f"未在 PDF 中定位到标题：{heading}")
    return found


def _register_cjk_font() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    for name, path, idx in (("YaHei", r"C:\Windows\Fonts\msyh.ttc", 0),
                            ("SimHei", r"C:\Windows\Fonts\simhei.ttf", 0)):
        if Path(path).exists():
            try:
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=idx))
                return name
            except Exception:
                continue
    raise RuntimeError("未找到可用的中文字体（msyh.ttc / simhei.ttf）")


def stamp_footer(src_pdf: Path, dst_pdf: Path, pages: dict[str, int]) -> None:
    """按书籍版式叠加页眉（左页书名、右页章名）与页脚（作者、外侧页码）。"""
    import io

    from pypdf import PdfReader, PdfWriter
    from reportlab.pdfgen import canvas

    font = _register_cjk_font()
    writer = PdfWriter(clone_from=str(src_pdf))
    total = len(writer.pages)
    book_title = "YouTube 热门榜单数据分析报告"
    starts = sorted((p, label) for a, label, _ in BODY_SECTIONS + APPENDIX_SECTIONS
                    if (p := pages.get(a)))
    for i, page in enumerate(writer.pages):
        if i == 0:  # 封面不排页眉页脚
            continue
        num = i + 1
        chapter = next((label for p, label in reversed(starts) if p <= num), "目 录")
        w, h = float(page.mediabox.width), float(page.mediabox.height)
        left, right = 51, w - 51
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(w, h))
        c.setStrokeColorRGB(0.85, 0.88, 0.91)
        c.setLineWidth(0.45)
        c.line(left, h - 58, right, h - 58)
        c.line(left, 32, right, 32)
        c.setFillColorRGB(0.42, 0.46, 0.52)
        c.setFont(font, 7.4)
        if num % 2 == 0:  # 左页：书名在左，页码在左
            c.drawString(left, h - 51, book_title)
            c.drawString(left, 21, f"— {num} —")
        else:  # 右页：章名在右，页码在右
            c.drawRightString(right, h - 51, chapter)
            c.drawRightString(right, 21, f"— {num} —")
        if SIGNATURE:
            c.setFont(font, 7.0)
            c.drawCentredString(w / 2, 21, SIGNATURE)
        c.save()
        buf.seek(0)
        overlay = PdfReader(buf).pages[0]
        page.merge_page(overlay)
    writer.add_metadata({
        "/Title": book_title,
        "/Author": AUTHOR_NAME,
        "/Subject": "10 国榜单数据的清洗口径、观看量分布与头部视频预测",
        "/Creator": "pipeline/06_build_portfolio.py",
    })
    with open(dst_pdf, "wb") as fh:
        writer.write(fh)


def main() -> None:
    html_path = REP / "index.html"
    if _browser() is None:
        html_path.write_text(build_html(), encoding="utf-8")
        print("[06] 未找到 Chrome/Edge，仅输出 HTML，跳过 PDF 导出")
        return

    pdf_path = REP / PDF_NAME
    raw_pdf = pdf_path.with_suffix(".raw.pdf")
    pages: dict[str, int] = {}
    for attempt in range(1, 5):
        html_text = build_html(pages)
        html_path.write_text(html_text, encoding="utf-8")
        print_pdf(html_path, raw_pdf)
        found = locate_pages(raw_pdf)
        if found == pages:
            print(f"[06] 目录页码第 {attempt} 次渲染后稳定")
            break
        pages = found
    else:
        raise RuntimeError("目录页码未收敛，请检查分页规则")
    print(f"[06] HTML: {html_path.name} ({len(html_text)/1024:.0f} KB)")
    try:
        stamp_footer(raw_pdf, pdf_path, pages)
    finally:
        raw_pdf.unlink(missing_ok=True)
    print(f"[06] PDF: {pdf_path.name} ({pdf_path.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
