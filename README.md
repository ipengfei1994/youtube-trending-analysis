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
| `data/` | 清洗后的中间表与字段说明 |

## 其他

- `analysis.ipynb`：与 pipeline 相同的逐格代码，可从 `raw/` 起按顺序执行。
- `explore.py`：本地交互探索页（Streamlit + Plotly），按国家、品类与日期筛选实时作图：
  `.venv\Scripts\python.exe -m streamlit run explore.py --server.port 8766`
- 随机种子固定为 42；时区、切分日期与统计口径参数在 `config.py` 中声明。
