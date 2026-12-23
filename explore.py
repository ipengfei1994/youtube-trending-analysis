"""本地探索应用：读取 v2 已构建的数据，筛选、交互作图与即时计算。

启动：
    .venv/Scripts/python.exe -m streamlit run explore.py \
        --server.address 127.0.0.1 --server.port 8766
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.formula.api as smf
import streamlit as st

import config as cfg

BLUE, SLATE, GRID = "#2C6E9B", "#5A6B7C", "#E2E8EE"
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["autoScale2d"]}

# 字段与指标中文名（底层列名不变，仅在展示与现算公式中统一使用中文）
COL_ZH = {
    "country": "国家", "video_id": "视频编号", "channel_title": "频道名称",
    "category": "品类", "title": "标题", "publish_local": "发布时间（当地）",
    "publish_utc": "发布时间（世界标准时）", "first_trending": "首次上榜日期",
    "last_trending": "末次上榜日期", "n_snapshots": "榜单记录数",
    "peak_views": "峰值观看量", "likes": "点赞数", "dislikes": "点踩数",
    "comment_count": "评论数", "comments_disabled": "评论已关闭",
    "ratings_disabled": "评分已关闭", "video_error_or_removed": "视频异常或已删除",
    "tags": "标签", "tags_count": "标签数量", "title_length": "标题长度",
    "description_length": "简介长度", "desc_has_url": "简介含链接",
    "days_on_trending": "在榜天数", "days_to_trend": "上榜延迟（天）",
    "publish_hour_local": "发布小时（当地）", "publish_weekday_local": "发布星期（当地）",
    "publish_hour_utc": "发布小时（世界标准时）", "publish_weekday_utc": "发布星期（世界标准时）",
    "publish_date_local": "发布日期（当地）", "log10_views": "观看量对数",
    "channel_key": "频道标识", "title_word_count": "标题词数",
    "title_upper_ratio": "标题大写比例", "title_has_digit": "标题含数字",
    "title_has_question": "标题含问号", "title_has_exclaim": "标题含感叹号",
    "title_has_bracket": "标题含括号", "title_has_emoji": "标题含表情",
    "tags_char_length": "标签字符长度", "tags_count_log": "标签数量对数",
    "desc_length_log": "简介长度对数", "publish_month": "发布月份",
    "is_weekend": "是否周末", "publish_hour_sin": "发布小时正弦",
    "publish_hour_cos": "发布小时余弦", "channel_prior_count": "频道既有视频数",
    "channel_prior_mean_log_views": "频道既往观看量对数均值",
    "channel_has_history": "频道有历史记录",
    "channel_prior_mean_log_views_filled": "频道既往均值（填充后）",
    "channel_prior_lift": "频道历史偏离",
    "channel_country_videos": "频道在该国视频数", "channel_global_videos": "频道总视频数",
    "n_countries_for_video": "上榜国家数", "like_rate": "点赞率",
    "dislike_rate": "点踩率", "comment_rate": "评论率", "engagement_rate": "互动率",
    "like_dislike_ratio": "赞踩比", "views_pct_in_country": "国内观看量分位",
    "views_pct_global": "全球观看量分位", "top10_in_country": "国内前10%",
    "top10_global": "全球前10%", "tag_bin": "标签数量分箱",
    "title_len_bin": "标题长度分箱", "days_to_trend_bin": "上榜延迟分箱",
    # 统计表专用列
    "actual_rate": "实际发生率", "auc": "曲线下面积", "auc_drop": "曲线下面积下降",
    "auc_drop_mean": "平均下降", "auc_drop_std": "下降标准差",
    "auc_without": "移除后曲线下面积", "base_rate": "基准发生率",
    "bin": "分箱", "brier": "布里尔分数", "coef": "系数", "coef_centered": "中心化系数",
    "dimension": "维度", "direction": "方向", "gini": "基尼系数", "group": "分组",
    "hi95": "95% 置信上界", "hour": "小时", "incremental_r2": "增量决定系数",
    "level": "分组取值", "lo95": "95% 置信下界", "logloss": "对数损失",
    "mean": "均值", "mean_days": "平均天数", "mean_log10": "观看量对数均值",
    "mean_over_median": "均值中位数比", "mean_pred": "平均预测概率",
    "mean_views": "平均观看量", "median": "中位数", "median_days": "中位天数",
    "median_days_on_trending": "在榜天数中位数", "median_days_to_trend": "上榜延迟中位数",
    "median_engagement_rate": "互动率中位数", "median_like_rate": "点赞率中位数",
    "median_views": "观看量中位数", "metric": "指标", "model": "模型",
    "model_group": "特征组", "n": "样本量", "n_cols": "特征数",
    "n_features": "特征数", "n_iter": "迭代次数", "n_removed_cols": "移除特征数",
    "name": "国家名称", "p": "显著性概率", "p90": "90 分位",
    "population_pct": "累计记录占比", "pr_auc": "精确率召回率曲线面积",
    "q_bh": "校正后显著性概率", "quantile": "分位数", "r2": "决定系数",
    "rank_flip": "排名变动", "rank_mean": "均值排名", "rank_median": "中位数排名",
    "rank_trim": "截尾均值排名", "removed_group": "移除的特征组",
    "roc_auc": "受试者工作特征曲线面积", "sem": "标准误",
    "share_1day": "仅上榜一天占比", "size": "样本量", "spearman_rho": "秩相关系数",
    "term": "变量", "test": "检验", "top10_lift": "前10%提升倍数",
    "top10_rate": "前10%占比", "top10_threshold": "前10%门槛",
    "top1_share": "前1%占比", "trim_mean": "截尾均值",
    "val_auc": "验证集曲线下面积", "value": "数值", "views_decile": "观看量十分位",
    "views_share": "累计观看量占比",
}

# 分类取值中文名
VAL_ZH = {
    **cfg.COUNTRY_NAMES,
    "Autos & Vehicles": "汽车与载具", "Comedy": "喜剧", "Education": "教育",
    "Entertainment": "娱乐", "Film & Animation": "影视与动画", "Gaming": "游戏",
    "Howto & Style": "教程与风格", "Movies": "电影", "Music": "音乐",
    "News & Politics": "新闻与政治", "Nonprofits & Activism": "公益与行动",
    "People & Blogs": "人物与博客", "Pets & Animals": "宠物与动物",
    "Science & Technology": "科学与技术", "Shows": "综艺节目", "Sports": "体育",
    "Trailers": "预告片", "Travel & Events": "旅行与活动", "Unknown": "未分类",
    "M0_intercept": "仅截距", "M1_country": "加入国家",
    "M2_country_category": "加入品类", "M3_plus_time": "加入发布时间",
    "M4_plus_metadata": "加入元数据",
    "publish_hour_joint": "发布小时联合检验",
    "publish_weekday_joint": "发布星期联合检验",
    "title_length_slope": "标题长度斜率", "tags_count_slope": "标签数量斜率",
    "structure_only": "仅结构特征", "time_only": "仅时间特征",
    "text_only": "仅文本元数据", "channel_only": "仅频道历史",
    "all_prepublish": "全部发布前特征",
    "LogisticRegression": "逻辑回归", "HistGradientBoosting": "梯度提升树",
    "channel_history": "频道历史", "structure": "结构特征", "time": "时间特征",
    "text_metadata": "文本元数据", "platform_flags": "平台标记",
    "baseline_constant_r2": "常数基线决定系数",
    "baseline_constant_mae_log10": "常数基线平均绝对误差",
    "gbdt_r2": "梯度提升树决定系数", "gbdt_mae_log10": "梯度提升树平均绝对误差",
    "0d": "当天", "1d": "1 天", "2-3d": "2–3 天", "4-7d": "4–7 天",
    "8-30d": "8–30 天", "30d+": "30 天以上",
    "positive": "正相关", "negative": "负相关",
    "country": "国家", "category": "品类",
    "tags_count_log": "标签数量对数", "title_length": "标题长度",
    "channel_prior_lift": "频道历史偏离",
}
WEEKDAYS = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
WEEKDAY_ZH = {str(i): d for i, d in enumerate(WEEKDAYS)}
VALUE_COLS = ["国家", "品类", "维度", "分组取值", "模型", "特征组", "分组",
              "移除的特征组", "检验", "变量", "指标", "方向", "标签数量分箱",
              "标题长度分箱", "上榜延迟分箱", "发布星期（当地）", "观看量十分位",
              "名称"]

ORDERED_BINS = {
    "标签数量分箱": ["0", "1-2", "3-5", "6-9", "10-14", "15-19", "20+"],
    "标题长度分箱": ["<=30", "31-45", "46-60", "61-75", "76+"],
    "上榜延迟分箱": ["当天", "1 天", "2–3 天", "4–7 天", "8–30 天", "30 天以上"],
    "发布星期（当地）": WEEKDAYS,
}


def localize(data: pd.DataFrame) -> pd.DataFrame:
    out = data.rename(columns=COL_ZH)
    for col in VALUE_COLS:
        if col not in out.columns:
            continue
        s = out[col].astype(str)
        if col == "发布星期（当地）":
            out[col] = pd.Categorical(s.map(WEEKDAY_ZH), categories=WEEKDAYS, ordered=True)
        elif col == "观看量十分位":
            out[col] = s.map(lambda v: f"第 {v} 十分位" if v.isdigit() else v)
        else:
            out[col] = s.map(lambda v: VAL_ZH.get(v, v))
    for col, order in ORDERED_BINS.items():
        if col in out.columns and col != "发布星期（当地）":
            out[col] = pd.Categorical(out[col].astype(str), categories=order, ordered=True)
    return out


def pstyle(fig, title="", x_title="", y_title="", height=360, legend=False):
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color="#1F3B54"), x=0.0),
        font=dict(family="Microsoft YaHei, SimHei, sans-serif", size=11, color=SLATE),
        margin=dict(l=52, r=20, t=42, b=48),
        height=height,
        paper_bgcolor="white", plot_bgcolor="white",
        hoverlabel=dict(font_size=11, font_family="Microsoft YaHei", bgcolor="white"),
        xaxis=dict(title=x_title, gridcolor=GRID, zeroline=False, linecolor=GRID),
        yaxis=dict(title=y_title, gridcolor=GRID, zeroline=False, linecolor=GRID),
        showlegend=legend,
        legend=dict(orientation="h", y=1.08, x=0, font=dict(size=10)),
    )
    return fig


@st.cache_data(show_spinner=False)
def load_features() -> pd.DataFrame:
    return localize(pd.read_parquet(cfg.DATA / "features.parquet"))


@st.cache_data(show_spinner=False)
def load_tables() -> dict[str, pd.DataFrame]:
    return {p.stem: localize(pd.read_csv(p)) for p in sorted(cfg.TABLES.glob("*.csv"))}


@st.cache_data(show_spinner=False)
def lorenz_curve(values: np.ndarray) -> pd.DataFrame:
    s = np.sort(values)
    cum = np.cumsum(s) / s.sum()
    return pd.DataFrame({
        "累计记录占比": np.linspace(0, 1, len(s) + 1) * 100,
        "累计观看量占比": np.concatenate([[0.0], cum]) * 100,
    })


def render_table(df: pd.DataFrame, max_rows: int = 500):
    st.dataframe(df.head(max_rows), width="stretch", hide_index=True)
    if len(df) > max_rows:
        st.caption(f"共 {len(df):,} 行，显示前 {max_rows} 行")


st.set_page_config(page_title="YouTube 榜单数据探索", layout="wide")
st.title("YouTube 榜单数据探索")

features = load_features()
tables = load_tables()

# 侧边栏：全局筛选
with st.sidebar:
    st.header("筛选条件")
    countries = st.multiselect(
        "国家", list(cfg.COUNTRY_NAMES.values()),
        default=list(cfg.COUNTRY_NAMES.values()),
    )
    categories = sorted(features["品类"].dropna().unique().tolist())
    picked_categories = st.multiselect("品类", categories, default=categories)
    dmin, dmax = features["首次上榜日期"].min(), features["首次上榜日期"].max()
    date_range = st.date_input(
        "首次上榜日期", value=(dmin, dmax), min_value=dmin, max_value=dmax,
    )
    history = st.radio("频道历史", ["全部", "有历史记录", "无历史记录"], horizontal=True)
    st.divider()
    st.caption(f"数据口径：{cfg.DATA / 'features.parquet'}")

mask = features["国家"].isin(countries) & features["品类"].isin(picked_categories)
if len(date_range) == 2:
    mask &= features["首次上榜日期"].between(
        pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))
if history == "有历史记录":
    mask &= features["频道有历史记录"] == 1
elif history == "无历史记录":
    mask &= features["频道有历史记录"] == 0
df = features.loc[mask].copy()

st.caption(f"当前筛选：{len(df):,} 条记录 / {df['国家'].nunique()} 个国家 · "
           f"峰值观看量中位数 {df['峰值观看量'].median():,.0f} · "
           f"均值 {df['峰值观看量'].mean():,.0f}")

tab_data, tab_dist, tab_rel, tab_stats = st.tabs(
    ["记录浏览", "分布与分组", "关系探索", "统计表与现算"])


# 1. 记录浏览
with tab_data:
    st.subheader("记录明细")
    cols_default = ["国家", "品类", "频道名称", "标题", "首次上榜日期",
                    "峰值观看量", "点赞数", "在榜天数", "标签数量", "标题长度"]
    show_cols = st.multiselect("显示字段", features.columns.tolist(), default=cols_default)
    render_table(df[show_cols])

    left, right = st.columns([1, 1])
    with left:
        st.subheader("数值字段分位数")
        num_cols = ["峰值观看量", "点赞数", "点踩数", "评论数", "在榜天数",
                    "上榜延迟（天）", "标签数量", "标题长度"]
        desc = df[num_cols].describe(percentiles=[.1, .25, .5, .75, .9, .99]).T
        st.dataframe(desc[["count", "mean", "10%", "50%", "90%", "99%"]]
                     .rename(columns={"count": "样本量", "mean": "均值",
                                      "10%": "10 分位", "50%": "中位数",
                                      "90%": "90 分位", "99%": "99 分位"})
                     .style.format("{:,.1f}"), width="stretch")
    with right:
        st.subheader("单条记录全字段")
        if len(df) > 0:
            idx = st.number_input("行号", min_value=0, max_value=len(df) - 1, value=0)
            row = df.iloc[int(idx)]
            st.dataframe(row.astype(str).to_frame("值"), width="stretch")


# 2. 分布与分组
with tab_dist:
    log_v = np.log10(df["峰值观看量"].clip(lower=1))
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Histogram(
            x=log_v, nbinsx=60, marker_color=BLUE, marker_line_color="white",
            hovertemplate="观看量对数 %{x:.2f}<br>记录数 %{y:,}<extra></extra>",
        ))
        fig.add_vline(x=float(np.median(log_v)), line_dash="dash",
                      line_color=SLATE, line_width=1)
        pstyle(fig, "观看量对数分布", "观看量对数", "记录数")
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    with b:
        lor = lorenz_curve(df["峰值观看量"].to_numpy())
        gini = 1 - 2 * np.trapezoid(lor["累计观看量占比"] / 100,
                                    lor["累计记录占比"] / 100)
        fig = go.Figure(go.Scatter(
            x=lor["累计记录占比"], y=lor["累计观看量占比"], mode="lines",
            line=dict(color=BLUE, width=2.2),
            hovertemplate="累计记录 %{x:.1f}%<br>累计观看量 %{y:.1f}%<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[0, 100], y=[0, 100], mode="lines",
            line=dict(color=SLATE, dash="dash", width=1), hoverinfo="skip",
        ))
        pstyle(fig, f"洛伦兹曲线（基尼系数 {gini:.3f}）",
               "累计记录占比（%）", "累计观看量占比（%）")
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

    st.subheader("分组对比")
    c1, c2, c3 = st.columns([1, 1, 1])
    group_by = c1.selectbox("分组维度", ["国家", "品类", "标签数量分箱", "标题长度分箱",
                                        "发布小时（当地）", "发布星期（当地）"])
    metric = c2.selectbox("统计量", ["中位数", "均值", "前10%占比", "记录数"])
    sort_desc = c3.checkbox("按数值降序", value=True)
    g = df.groupby(group_by, observed=True)
    agg = {
        "中位数": g["峰值观看量"].median(),
        "均值": g["峰值观看量"].mean(),
        "前10%占比": g["国内前10%"].mean(),
        "记录数": g.size(),
    }[metric].sort_values(ascending=not sort_desc)
    counts = g.size()
    labels = [str(x) for x in agg.index]
    n_vals = [int(counts.loc[x]) for x in agg.index]
    val_fmt = "%{x:,.0f}" if metric in ("中位数", "均值", "记录数") else "%{x:.3f}"
    fig = go.Figure(go.Bar(
        y=labels, x=agg.values, orientation="h",
        marker_color=BLUE, customdata=n_vals,
        hovertemplate="%{y}<br>" + metric + " " + val_fmt +
                      "<br>记录数 %{customdata:,}<extra></extra>",
    ))
    pstyle(fig, f"按 {group_by} 分组 · {metric}",
           metric, "", height=max(340, 32 * len(agg) + 90))
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    st.dataframe(agg.rename(metric).to_frame(), width="stretch")


# 3. 关系探索
with tab_rel:
    numeric = df.select_dtypes(include="number").columns.tolist()
    a, b = st.columns([1, 1])
    with a:
        x = st.selectbox("横轴", numeric, index=numeric.index("标签数量对数")
                         if "标签数量对数" in numeric else 0)
        y = st.selectbox("纵轴", numeric, index=numeric.index("观看量对数")
                         if "观看量对数" in numeric else 1)
        n_sample = st.slider("抽样点数", 1000, 20000, 5000, step=1000)
        sample = df.dropna(subset=[x, y]).sample(
            n=min(n_sample, len(df)), random_state=cfg.SEED).reset_index()
        rho = sample[x].corr(sample[y], method="spearman")
        hover = (
            sample["国家"] + " · " + sample["品类"].fillna("") + "<br>" +
            sample["标题"].fillna("").str.slice(0, 46) + "<br>" +
            "频道：" + sample["频道名称"].fillna("").str.slice(0, 28) + "<br>" +
            "峰值观看量：" + sample["峰值观看量"].map(lambda v: f"{v:,.0f}")
        )
        fig = go.Figure(go.Scattergl(
            x=sample[x], y=sample[y], mode="markers",
            marker=dict(size=5, color=BLUE, opacity=0.35),
            text=hover, customdata=sample["index"].to_numpy(),
            hovertemplate="%{text}<br>" + x + " = %{x:.3f}<br>" + y +
                          " = %{y:.3f}<extra></extra>",
        ))
        pstyle(fig, f"秩相关系数 = {rho:.4f} · 可框选或套索下钻", x, y)
        sel = st.plotly_chart(
            fig, width="stretch", config=PLOT_CONFIG,
            on_select="rerun", selection_mode=["points", "box", "lasso"],
            key="scatter",
        )
        picked = sel.selection.points if sel else []
        if picked:
            rows = [int(np.asarray(p["customdata"]).flat[0]) for p in picked]
            st.caption(f"已选中 {len(rows):,} 条记录")
            render_table(df.iloc[rows][["国家", "品类", "频道名称", "标题",
                                        "峰值观看量", "标签数量", "标题长度"]], 100)
    with b:
        bin_col = st.selectbox("按分箱看趋势",
                               ["标签数量分箱", "标题长度分箱", "发布小时（当地）",
                                "发布星期（当地）", "上榜延迟分箱"])
        trend = df.groupby(bin_col, observed=True).agg(
            样本量=("峰值观看量", "size"),
            观看量中位数=("峰值观看量", "median"),
            观看量对数均值=("观看量对数", "mean"),
        ).reset_index()
        tx = trend[bin_col].astype(str)
        fig = go.Figure(go.Scatter(
            x=tx, y=trend["观看量对数均值"], mode="lines+markers",
            line=dict(color=BLUE, width=2), marker=dict(size=7),
            customdata=np.stack([trend["样本量"], trend["观看量中位数"]], axis=-1),
            hovertemplate=bin_col + " = %{x}<br>观看量对数均值 = %{y:.4f}" +
                          "<br>观看量中位数 = %{customdata[1]:,.0f}" +
                          "<br>记录数 = %{customdata[0]:,}<extra></extra>",
        ))
        pstyle(fig, "分组均值（观看量对数）", bin_col, "观看量对数均值")
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
        st.dataframe(trend, width="stretch", hide_index=True)

    st.subheader("发布小时：原始均值与调整后系数")
    raw_h = tables["t04_hour_raw"]
    adj_h = tables["t05_hour_cluster_adjusted"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=raw_h["发布小时（当地）"],
        y=raw_h["均值"] - raw_h["均值"].mean(),
        mode="lines+markers", name="原始（去均值）",
        line=dict(color=SLATE, width=1.6, dash="dash"), marker=dict(size=6),
        hovertemplate="小时 %{x}<br>原始偏离 %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=adj_h["小时"], y=adj_h["中心化系数"],
        mode="lines+markers", name="控制国家与品类后",
        line=dict(color=BLUE, width=2.2), marker=dict(size=7),
        customdata=np.stack([adj_h["95% 置信下界"], adj_h["95% 置信上界"]], axis=-1),
        hovertemplate="小时 %{x}<br>系数 %{y:.4f}<br>95% 置信区间 [" +
                      "%{customdata[0]:.4f}, %{customdata[1]:.4f}]<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([adj_h["小时"], adj_h["小时"][::-1]]),
        y=np.concatenate([adj_h["95% 置信上界"], adj_h["95% 置信下界"][::-1]]),
        fill="toself", fillcolor="rgba(44,110,155,0.12)",
        line=dict(width=0), hoverinfo="skip", showlegend=False,
    ))
    fig.add_hline(y=0, line_color=GRID, line_width=1)
    pstyle(fig, "", "发布小时（当地）", "观看量对数偏离", legend=True)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)


# 4. 统计表与现算
with tab_stats:
    st.subheader("已生成的统计表")
    name = st.selectbox("选择表", list(tables.keys()),
                        format_func=lambda k: k[1:3] + " " + {
                            "t01_lorenz": "洛伦兹曲线", "t02_category_distribution": "品类分布",
                            "t03_variance_ladder": "嵌套模型决定系数",
                            "t04_hour_raw": "发布小时原始均值",
                            "t05_hour_cluster_adjusted": "发布小时调整后系数",
                            "t06_title_length_by_category": "标题长度与品类相关性",
                            "t07_title_length_bins": "标题长度分箱",
                            "t08_tags_bins": "标签数量分箱",
                            "t09_tags_by_category": "标签数量与品类相关性",
                            "t10_fdr_correction": "多重检验校正",
                            "t11_quantile_regression": "分位数回归",
                            "t12_engagement_by_view_decile": "互动率与观看量十分位",
                            "t13_duration_by_country": "在榜天数分国家",
                            "t14_country_overview": "各国概览",
                            "t15_feature_group_baselines": "分组特征基线",
                            "t16_model_comparison": "模型对比",
                            "t17_calibration": "概率校准",
                            "t18_auc_by_segment": "分群体曲线下面积",
                            "t19_ablation": "特征组消融",
                            "t20_group_permutation": "特征组联合置换",
                            "t21_regression_metrics": "回归误差指标",
                        }.get(k, ""))
    render_table(tables[name], max_rows=200)

    st.subheader("按当前筛选现算回归")
    default_formula = ("观看量对数 ~ 标签数量对数 + 标题长度 "
                       "+ C(国家) + C(品类)")
    formula = st.text_area("回归公式（C(字段) 表示按该字段设置分组项）",
                           value=default_formula, height=70)
    cluster = st.checkbox("按频道聚类标准误", value=True)
    if st.button("运行回归", type="primary"):
        try:
            fit = smf.ols(formula, data=df).fit(
                cov_type="cluster" if cluster else "nonrobust",
                cov_kwds={"groups": df["频道标识"]} if cluster else None,
            )
            ci = fit.conf_int()
            ci.columns = ["95% 置信下界", "95% 置信上界"]
            coef = pd.DataFrame({
                "系数": fit.params, "标准误": fit.bse, "t 值": fit.tvalues,
                "显著性概率": fit.pvalues,
            }).join(ci)
            st.caption(f"样本量 = {int(fit.nobs):,} · 决定系数 = {fit.rsquared:.4f} · "
                       f"调整决定系数 = {fit.rsquared_adj:.4f}")
            st.dataframe(coef.style.format("{:.5f}"), width="stretch")
        except Exception as exc:
            st.error(f"公式无法计算：{exc}")
