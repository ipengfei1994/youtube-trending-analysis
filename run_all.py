"""v2 一键复现入口。

用法：
    python run_all.py               # 从 raw/ 开始跑完全部阶段
    python run_all.py --step 04     # 仅重跑指定阶段
    python run_all.py --step 03,04  # 重跑多个阶段
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent / "pipeline"
STEPS = {
    "01": "01_ingest_and_contract.py",
    "02": "02_feature_engineering.py",
    "03": "03_eda_and_inference.py",
    "04": "04_modeling.py",
    "04b": "04b_diagnostics.py",
    "05": "05_make_figures.py",
    "06": "06_build_portfolio.py",
}


def main() -> None:
    selected = list(STEPS)
    if "--step" in sys.argv:
        arg = sys.argv[sys.argv.index("--step") + 1]
        selected = [s.strip() for s in arg.split(",") if s.strip() in STEPS]
        if not selected:
            raise SystemExit(f"无效 --step，可选: {', '.join(STEPS)}")
    for key in selected:
        script = PIPELINE / STEPS[key]
        print(f"\n{'='*72}\n[STEP {key}] {script.name}\n{'='*72}")
        subprocess.run([sys.executable, str(script)], check=True)
    print(f"\n[OK] 完成阶段 {', '.join(selected)}")


if __name__ == "__main__":
    main()
