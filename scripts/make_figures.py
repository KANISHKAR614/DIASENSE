"""Redraw the EDA and SHAP summary figures from the data and the *saved* artifacts (no training).

The EDA figures use the training split only; the recomputed EDA summary must equal reports/metrics.json.

Uses the same training split, 200 test records and 50-row SHAP background as scripts/train.py, and checks
that the recomputed mean |SHAP| still equals reports/metrics.json before writing anything. Run:
    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from diasense import config as C
from diasense import data as D
from diasense import eda
from diasense.explain import shapley_values
from diasense.plots import shap_summary_figure


def main():
    rep = json.loads((C.REPORTS / "metrics.json").read_text())
    if D.sha256(C.RAW_CSV) != rep["dataset"]["sha256"]:
        sys.exit("Dataset does not match reports/metrics.json; refusing to redraw figures.")
    df, _ = D.clean(D.load_raw())
    X_tr, X_te, y_tr, y_te = D.split(df)

    summary = json.loads(json.dumps(eda.run(X_tr.assign(**{C.TARGET: y_tr}), write_summary=False), default=str))
    if summary != rep["eda"]:
        sys.exit("Recomputed EDA summary differs from reports/metrics.json; check the data and code.")
    print("wrote eda_*.png (EDA summary matches metrics.json)")
    (C.REPORTS / "eda_charts.json").write_text(json.dumps(eda.chart_data(X_tr.assign(**{C.TARGET: y_tr})), indent=1))
    print("wrote reports/eda_charts.json (data behind the interactive EDA charts)")

    bg = pd.read_csv(C.ARTIFACTS / "shap_background.csv")
    idx = np.random.default_rng(C.SEED).choice(len(X_te), 200, replace=False)   # as in scripts/train.py
    rows = X_te.iloc[idx]
    for stage in (1, 2):
        key, feats = rep["selected"][str(stage)], C.STAGE_FEATURES[stage]
        model = joblib.load(C.ARTIFACTS / f"stage{stage}_model.joblib")
        f = lambda d, m=model, ft=feats: m.predict_proba(d[ft])[:, 1]
        sv = np.array([[shapley_values(f, r, bg, feats)["contributions"][c] for c in feats]
                       for r in rows.to_dict("records")])
        got = dict(zip(feats, np.abs(sv).mean(0).round(5).tolist()))
        if got != rep["explainability"][key]["mean_abs_shap"]:
            sys.exit(f"Stage {stage} SHAP values differ from reports/metrics.json; refusing to redraw.")
        shap_summary_figure(sv, rows, feats, f"Stage {stage} SHAP summary — {rep['models'][key]['model']}",
                            C.FIGURES / f"shap_summary_stage{stage}.png")
        print(f"wrote shap_summary_stage{stage}.png (mean |SHAP| matches metrics.json)")


if __name__ == "__main__":
    main()
