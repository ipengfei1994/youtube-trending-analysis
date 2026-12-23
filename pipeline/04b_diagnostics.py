"""阶段 04b｜时间漂移、概率校准与冷启动诊断。

仅使用验证集拟合校准器，在测试集评估，不触碰训练标签与特征口径。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as CFG

TAB = CFG.TABLES
R = json.loads(CFG.RESULTS.read_text(encoding="utf-8"))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    total = 0.0
    for b in np.unique(q):
        m = q == b
        total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def main() -> None:
    df = pd.read_parquet(CFG.DATA / "features.parquet")
    reg = pd.read_csv(CFG.DATA / "feature_registry.csv")
    prepub = [c for c in reg.loc[reg["pre_publish_model_ready"], "feature"].tolist()
              if c not in ("channel_key", "publish_month")]
    cat_levels = {c: sorted(df[c].astype(str).unique()) for c in ("country", "category")}

    def make_matrix(d: pd.DataFrame) -> np.ndarray:
        parts = []
        for c in prepub:
            if c in cat_levels:
                parts.append(pd.get_dummies(pd.Categorical(d[c], categories=cat_levels[c]),
                                            prefix=c, dtype="float32").to_numpy())
            else:
                parts.append(d[c].to_numpy(dtype="float32").reshape(-1, 1))
        return np.hstack(parts).astype("float32")

    cut_val, cut_test = pd.Timestamp(CFG.SPLIT_VAL_START), pd.Timestamp(CFG.SPLIT_TEST_START)
    tr = df[df["first_trending"] < cut_val]
    va = df[(df["first_trending"] >= cut_val) & (df["first_trending"] < cut_test)]
    te = df[df["first_trending"] >= cut_test].copy()
    X_tr, X_va, X_te = make_matrix(tr), make_matrix(va), make_matrix(te)
    y_tr = tr["top10_in_country"].to_numpy(int)
    y_va = va["top10_in_country"].to_numpy(int)
    y_te = te["top10_in_country"].to_numpy(int)

    from sklearn.ensemble import HistGradientBoostingClassifier
    gb = HistGradientBoostingClassifier(
        max_iter=260, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=60,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.12,
        n_iter_no_change=15, random_state=CFG.SEED)
    gb.fit(X_tr, y_tr)
    p_va = gb.predict_proba(X_va)[:, 1]
    p_te = gb.predict_proba(X_te)[:, 1]

    # ---------------------------------------------------------- 时间漂移
    drift = []
    for name, d in (("训练集", tr), ("验证集", va), ("测试集", te)):
        drift.append({"时期": name, "样本量": len(d), "头部比例": float(d["top10_in_country"].mean()),
                      "观看量中位数": float(d["peak_views"].median()),
                      "观看量均值": float(d["peak_views"].mean())})
    monthly = []
    for ym, d in df.groupby(df["first_trending"].dt.to_period("M")):
        monthly.append({"时期": str(ym), "样本量": len(d),
                        "头部比例": float(d["top10_in_country"].mean()),
                        "观看量中位数": float(d["peak_views"].median()),
                        "观看量均值": float(d["peak_views"].mean())})
    drift_df = pd.DataFrame(drift + monthly)
    drift_df.to_csv(TAB / "t22_time_drift.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------- 概率校准（验证集拟合，测试集评估）
    eps = 1e-6
    pv, pt = np.clip(p_va, eps, 1 - eps), np.clip(p_te, eps, 1 - eps)
    platt = LogisticRegression(alpha=1e-6, max_iter=500).fit(logit(pv).reshape(-1, 1), y_va)
    p_platt = platt.predict_proba(logit(pt).reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_va, y_va)
    p_iso = iso.predict(p_te)

    cal_rows = []
    for name, p in (("校准前（GBDT）", p_te), ("Platt 校准", p_platt), ("保序回归校准", p_iso)):
        cal_rows.append({"方法": name, "平均预测概率": float(p.mean()),
                         "实际头部比例": float(y_te.mean()),
                         "Brier": float(brier_score_loss(y_te, p)),
                         "对数损失": float(log_loss(y_te, p)),
                         "期望校准误差": ece(y_te, p),
                         "ROC-AUC": float(roc_auc_score(y_te, p))})
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(TAB / "t23_calibration_comparison.csv", index=False, encoding="utf-8-sig")

    q = pd.qcut(p_te, 10, labels=False, duplicates="drop")
    bins = pd.DataFrame({"bin": q, "y": y_te, "raw": p_te, "platt": p_platt, "iso": p_iso})
    bins_df = bins.groupby("bin", observed=True).agg(
        n=("y", "size"), 实际比例=("y", "mean"),
        校准前=("raw", "mean"), Platt=("platt", "mean"), 保序回归=("iso", "mean")
    ).reset_index(drop=True)
    bins_df.to_csv(TAB / "t25_calibration_bins.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------- 冷启动分层
    te["p"] = p_te
    te["prior_bucket"] = pd.cut(te["channel_prior_count"], [-1, 0, 2, 9, 100000],
                                labels=["无历史", "1–2 条", "3–9 条", "10 条及以上"])
    cold = []
    for name, g in te.groupby("prior_bucket", observed=True):
        y, p = g["top10_in_country"].to_numpy(int), g["p"].to_numpy()
        cold.append({"频道历史": str(name), "样本量": len(g), "头部比例": float(y.mean()),
                     "ROC-AUC": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
                     "PR-AUC": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
                     "Brier": float(brier_score_loss(y, p))})
    cold_df = pd.DataFrame(cold)
    cold_df.to_csv(TAB / "t24_cold_start.csv", index=False, encoding="utf-8-sig")

    R["modeling"]["diagnostics"] = {
        "drift": drift,
        "calibration": cal_rows,
        "calibration_bins": bins_df.to_dict("records"),
        "cold_start": cold,
    }
    CFG.RESULTS.write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[04b] 时间漂移 / 校准 / 冷启动诊断完成")
    print(cal_df.round(4).to_string(index=False))
    print(cold_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
