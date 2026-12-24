# YouTube Trending 数据分析

对 Kaggle YouTube Trending 数据集 10 个国家 2017-11 至 2018-06 的每日榜单记录做清洗、特征构造、统计分析与预测建模。

仓库只包含代码；运行后会在本地生成中间数据、统计表、图件与分析报告。

## 复现步骤

### 1. 克隆仓库

```bash
git clone https://github.com/ipengfei1994/youtube-trending-analysis.git
cd youtube-trending-analysis
```

### 2. 下载数据集

从 Kaggle 下载 [YouTube Trending Videos Dataset](https://www.kaggle.com/datasets/datasnaek/youtube-new)，解压后把 10 个国家的 CSV 与类目 JSON 放入项目根目录 `raw/`，文件名保持原样：

```
youtube-trending-analysis/
├── raw/
│   ├── USvideos.csv
│   ├── US_category_id.json
│   ├── GBvideos.csv
│   ├── GB_category_id.json
│   └── ...（共 10 国：US、GB、CA、DE、FR、RU、MX、IN、JP、KR）
└── run_all.py
```

### 3. 安装依赖

Python 3.13，在项目根目录执行：

```bash
python -m venv .venv

# Windows
.venv\Scripts\pip install -r requirements.txt
# macOS / Linux
.venv/bin/pip install -r requirements.txt
```

### 4. 运行

```bash
# Windows
.venv\Scripts\python.exe run_all.py
# macOS / Linux
.venv/bin/python run_all.py
```

全部阶段约需 5 分钟。只重跑某一阶段可用 `--step`，可选 `01`–`06` 与 `04b`：

```bash
.venv\Scripts\python.exe run_all.py --step 04      # 只重跑预测建模
.venv\Scripts\python.exe run_all.py --step 05,06   # 重跑图表与报告
```

生成 PDF 需要本机装有 Chrome 或 Edge（无头打印）；没有时 06 阶段只输出 HTML 报告。

### 5. 查看结果

| 路径 | 内容 |
|---|---|
| `report/index.html`、`report/YouTube_Trending_数据分析报告.pdf` | 分析报告（06 阶段生成） |
| `outputs/tables/` | 25 张统计表 |
| `outputs/figures/` | 报告图件 |
| `outputs/results.json` | 报告正文数字 |
| `data/` | 清洗后的中间表、字段字典、特征登记表与校验日志 |

## 数据校验与异常样例

01 阶段按列类型、空值率与时区逐项校验，任一项不通过即中止。在 `raw/` 固定副本上的校验结果：

| 项目 | 数量 |
|---|---|
| 原始每日榜单记录 | 375,942 |
| 同日重复（保留观看量最高行） | 14,518 |
| 按国家与视频合并后 | 207,148 |
| 已删除视频 `video_error_or_removed` | 99 |
| 发布时间晚于首次上榜 | 4 |
| 分析主表 | 207,045（对应 184,219 个不同视频） |

被剔除的异常样例：`RK_B4Ez4_5Q`（US，已删除，2,618,344 views）；`WIdQyd0Dq-s`（JP，榜单日 2018-05-31，当地时间发布 2018-06-01）。逐国明细见 `data/ingest_audit.csv`，字段空值率见 `data/quality_report.json`。

## 替代方案对比与敏感性检查

- **按行分析 vs 按国家与视频合并**：直接拿每日记录计算时，英国占 10.71%、美国占 11.32%（英国在榜天数中位数 11 天、美国 6 天、多数国家 1 天）；合并后分别降为 1.58% 和 3.07%，全样本观看量中位数由 176,674 降为 91,703，基尼系数由 0.8511 降为 0.8187。因此统一以合并后的主表为分析单元。
- **分位数回归子样本敏感性**：全量 `quantreg` 迭代过慢，使用 40,000 行固定种子 42 的子样本；换种子 7、2024 及扩至 80,000 行复跑后，0.50 分位 `tags_count_log` 系数落在 0.0183–0.0222，0.90 分位落在 0.0007–0.0089，方向与量级稳定。
- **概率校准**：Platt 缩放（ECE 0.0066，LogLoss 0.2338）与保序回归（0.0067、0.2355）均以验证集拟合、测试集评估，最终采用单参数 Platt，避免阶梯状输出在新时期失真。

随机种子固定为 42；时区、切分日期与统计口径参数在 `config.py` 中声明。

## 其他

- `analysis.ipynb`：与 pipeline 相同的逐格代码，可从 `raw/` 起按顺序执行。
- `explore.py`：本地交互探索页（Streamlit + Plotly），按国家、品类与日期筛选实时作图：
  `.venv\Scripts\python.exe -m streamlit run explore.py --server.port 8766`
- 报告文字经 AI 辅助润色与结构化，数据分析、代码与结果校验由作者完成。
