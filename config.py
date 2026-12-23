"""v2 全局配置：路径、口径、时区、事先设定的分析计划与随机种子。

设计约定
--------
1. v2 完全自包含：只从项目根 raw/ 读取原始数据，所有产物写入 v2/ 下，不依赖 v1 的 src/ 或 data/。
2. 所有报告数字由 pipeline 写入 v2/outputs/results.json，作品集只读取该文件，杜绝口径漂移。
3. 分析口径在查看结果之前确定，并做多重检验校正，避免事后挑选结论。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# 兼容两种目录布局：v2/ 作为子目录，或本目录作为仓库根目录
V2 = Path(__file__).resolve().parent
ROOT = V2.parent if (V2.parent / "raw").exists() else V2
RAW = ROOT / "raw"
DATA = V2 / "data"
TABLES = V2 / "outputs" / "tables"
FIGURES = V2 / "outputs" / "figures"
REPORT = V2 / "report"
RESULTS = V2 / "outputs" / "results.json"

# 报告署名（可选，默认留空）：取本地 profile.json 或环境变量，不写入版本控制
AUTHOR_NAME = os.environ.get("YT_REPORT_AUTHOR", "")
AUTHOR_EMAIL = os.environ.get("YT_REPORT_EMAIL", "")
if (V2 / "profile.json").exists():
    _profile = json.loads((V2 / "profile.json").read_text(encoding="utf-8"))
    AUTHOR_NAME = _profile.get("name", AUTHOR_NAME)
    AUTHOR_EMAIL = _profile.get("email", AUTHOR_EMAIL)

SEED = 42

# 分析单元 = (country, video_id)；10 国代表时区（US/CA 用东部，RU 用莫斯科）
COUNTRIES = ["US", "GB", "CA", "DE", "FR", "RU", "MX", "IN", "JP", "KR"]
COUNTRY_NAMES = {
    "US": "美国", "GB": "英国", "CA": "加拿大", "DE": "德国", "FR": "法国",
    "RU": "俄罗斯", "MX": "墨西哥", "IN": "印度", "JP": "日本", "KR": "韩国",
}
TIMEZONES = {
    "US": "America/New_York",
    "CA": "America/Toronto",
    "GB": "Europe/London",
    "DE": "Europe/Berlin",
    "FR": "Europe/Paris",
    "RU": "Europe/Moscow",
    "MX": "America/Mexico_City",
    "IN": "Asia/Kolkata",
    "JP": "Asia/Tokyo",
    "KR": "Asia/Seoul",
}

USECOLS = [
    "video_id", "trending_date", "title", "channel_title", "category_id",
    "publish_time", "tags", "views", "likes", "dislikes", "comment_count",
    "comments_disabled", "ratings_disabled", "video_error_or_removed", "description",
]

# 时间外验证切分（按首次上榜日）
SPLIT_VAL_START = "2018-03-01"
SPLIT_TEST_START = "2018-05-01"

# 分析计划：先确定口径与判定标准，再查看结果
ANALYSIS_PLAN = [
    {
        "id": "D1", "type": "决策问题",
        "question": "上榜视频的观看量差异，主要来自品类/市场结构，还是创作者可控的发布策略？",
        "metric": "偏 η² / 增量 R²（因变量 log10 峰值观看量）",
    },
    {
        "id": "H1", "type": "假设",
        "hypothesis": "观看量高度右偏，均值排名与中位数排名显著不一致",
        "test": "Gini、Top1% 份额、均值/中位比、品类排名 Spearman ρ",
        "criterion": "均值/中位比 > 3 且至少 3 个品类排名翻转",
    },
    {
        "id": "H2", "type": "假设",
        "hypothesis": "国家与品类是主要结构因子，解释力远高于发布时段/星期",
        "test": "嵌套 OLS 增量 R²（国家+品类 vs 时段+星期）",
        "criterion": "结构因子 R² > 5 × 时间因子 R²",
    },
    {
        "id": "H3", "type": "假设",
        "hypothesis": "当地发布小时的「最优时段」在控制混淆后效应大幅衰减",
        "test": "未调整 log 观看极差 vs 控制品类+国家+频道聚类稳健 SE 的调整极差；BH-FDR",
        "criterion": "调整极差/未调整极差 < 0.5 且联合检验 BH-q ≥ 0.05",
    },
    {
        "id": "H4", "type": "假设",
        "hypothesis": "标题长度与观看量无稳定单调关系，且方向随品类反转",
        "test": "分品类 Spearman ρ + 频道聚类稳健 OLS + BH-FDR",
        "criterion": "全样本 |ρ| < 0.05 且分品类符号不一致",
    },
    {
        "id": "H5", "type": "假设",
        "hypothesis": "标签数量与观看量正向关联，而非「6–10 个最佳」",
        "test": "分箱中位数 + 频道聚类稳健 OLS 斜率 + BH-FDR",
        "criterion": "分箱中位数单调递增且斜率 BH-q < 0.05",
    },
    {
        "id": "H6", "type": "假设",
        "hypothesis": "发布前信息对「国家内观看前 10%」有中等判别力，但驱动力来自「谁在发、发什么」而非「怎么发」",
        "test": "时间外测试集 ROC-AUC / PR-AUC / 校准 Brier + 置换重要性分组占比",
        "criterion": "Test AUC ∈ [0.72, 0.88]；结构+频道类特征重要性 > 时间与文本策略类",
    },
]
