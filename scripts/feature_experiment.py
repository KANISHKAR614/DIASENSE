"""Feature-engineering and feature-ablation experiment (cross-validation on the training split only).

This fits *throw-away* CV models; it never touches artifacts/ or the test split. It extends the raw-vs-engineered
comparison in scripts/train.py by keeping the per-fold scores (same 5 folds, seed 42), so the difference can be
tested with the Nadeau-Bengio corrected paired t-test, and by adding:
  - the selected model family (HistGradientBoosting with the deployed hyperparameters);
  - a Stage 1 drop-one-feature ablation (each input replaced by a constant, i.e. no information) for that model.
The Logistic Regression / Decision Tree means must equal reports/metrics.json (checked before writing).
Writes reports/feature_experiment.json and reports/feature_experiment.md. Run:
    python scripts/feature_experiment.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from diasense import config as C
from diasense import data as D
from diasense.evaluation import corrected_paired_ttest
from diasense.features import build_pipeline

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}


def models_for(stage: int, deploy: dict) -> dict:
    hp = deploy["stages"][str(stage)]["best_params"]
    return {"Logistic Regression": LogisticRegression(max_iter=2000),          # as in scripts/train.py
            "Decision Tree": DecisionTreeClassifier(random_state=C.SEED),
            "Gradient Boosting (deployed params)": HistGradientBoostingClassifier(max_iter=300, random_state=C.SEED, **hp)}


def fold_scores(pipe, X, y, cv) -> dict:
    r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=-1)
    return {k: r[f"test_{k}"].tolist() for k in SCORING}


def main():
    t0 = time.time()
    rep = json.loads((C.REPORTS / "metrics.json").read_text())
    deploy = json.loads((C.ARTIFACTS / "deployment.json").read_text())
    if D.sha256(C.RAW_CSV) != rep["dataset"]["sha256"]:
        sys.exit("Dataset does not match reports/metrics.json; refusing to run.")
    df, _ = D.clean(D.load_raw())
    X_tr, _, y_tr, _ = D.split(df)
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)        # the folds used by scripts/train.py
    n_test = len(X_tr) // C.CV_FOLDS
    n_train = len(X_tr) - n_test

    out = {"generated_at": None, "folds": C.CV_FOLDS, "train_records": len(X_tr), "comparisons": {}, "ablation_stage1": {}}
    for stage in (1, 2):
        for name, est in models_for(stage, deploy).items():
            raw = fold_scores(build_pipeline(stage, clone(est), engineered=False), X_tr, y_tr, cv)
            eng = fold_scores(build_pipeline(stage, clone(est), engineered=True), X_tr, y_tr, cv)
            row = {"raw": raw, "engineered": eng,
                   "test": {k: corrected_paired_ttest(np.subtract(eng[k], raw[k]), n_train, n_test) for k in SCORING}}
            out["comparisons"][f"stage{stage}|{name}"] = row
            print(f"stage {stage} {name}: dPR-AUC {row['test']['pr_auc']['mean_diff']:+.4f} "
                  f"(p={row['test']['pr_auc']['p_value']:.3f})  [{time.time() - t0:.0f}s]", flush=True)

    # Consistency with the experiment recorded by scripts/train.py
    for key, ref in rep["feature_engineering_experiment"].items():
        got = out["comparisons"][key]
        for variant in ("raw", "engineered"):
            if abs(np.mean(got[variant]["pr_auc"]) - ref[variant]["pr_auc_mean"]) > 1e-9:
                sys.exit(f"{key} {variant} does not reproduce reports/metrics.json; refusing to write.")
    out["reproduces_metrics_json"] = True

    # Stage 1 ablation with the selected model family: each input replaced by a constant (= removed)
    est = models_for(1, deploy)["Gradient Boosting (deployed params)"]
    base = fold_scores(build_pipeline(1, clone(est), engineered=True), X_tr, y_tr, cv)
    out["ablation_stage1"]["all six inputs"] = {"scores": base}
    for f in C.STAGE1_FEATURES:
        const = "none" if f in C.CATEGORICAL else 0
        abl = fold_scores(build_pipeline(1, clone(est), engineered=True), X_tr.assign(**{f: const}), y_tr, cv)
        out["ablation_stage1"][f"without {f}"] = {
            "scores": abl, "test": {k: corrected_paired_ttest(np.subtract(abl[k], base[k]), n_train, n_test) for k in SCORING}}
        print(f"ablation without {f}: dPR-AUC {np.mean(abl['pr_auc']) - np.mean(base['pr_auc']):+.4f}", flush=True)

    out["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out["runtime_seconds"] = round(time.time() - t0, 1)
    (C.REPORTS / "feature_experiment.json").write_text(json.dumps(out, indent=2))
    (C.REPORTS / "feature_experiment.md").write_text(markdown(out))
    print(markdown(out))


def markdown(o) -> str:
    L = ["# DiaSense — Feature-engineering experiment (5-fold CV, training split only)", "",
         f"Generated by `scripts/feature_experiment.py` at {o['generated_at']} ({o['runtime_seconds']} s). "
         "CV models only: artifacts/ and the test split are untouched. Same folds as `scripts/train.py`; the Logistic "
         "Regression and Decision Tree means reproduce `reports/metrics.json`.", "",
         "Engineered = WHO BMI class, age×BMI/100, comorbidity count, adult flag (+ ADA HbA1c/glucose range flags in Stage 2). "
         "p = Nadeau–Bengio corrected paired t-test over the 5 folds (low power; p ≥ 0.05 means no evidence of a difference).", "",
         "| Stage | Model | PR-AUC raw | PR-AUC engineered | Δ (sd) | folds improved | p | ROC-AUC Δ | p |", "|---|---|---|---|---|---|---|---|---|"]
    for key, r in o["comparisons"].items():
        stage, name = key.split("|")
        t, u = r["test"]["pr_auc"], r["test"]["roc_auc"]
        L.append(f"| {stage[-1]} | {name} | {np.mean(r['raw']['pr_auc']):.4f} | {np.mean(r['engineered']['pr_auc']):.4f} | "
                 f"{t['mean_diff']:+.4f} ({t['sd_diff']:.4f}) | {t['folds_improved']}/{t['folds']} | {t['p_value']:.3f} | "
                 f"{u['mean_diff']:+.4f} | {u['p_value']:.3f} |")
    base = o["ablation_stage1"]["all six inputs"]["scores"]
    L += ["", "## Stage 1 ablation (Gradient Boosting, deployed hyperparameters, engineered features)", "",
          f"All six inputs: PR-AUC {np.mean(base['pr_auc']):.4f}, ROC-AUC {np.mean(base['roc_auc']):.4f}. "
          "Removing an input = replacing it with a constant before feature engineering.", "",
          "| Removed input | PR-AUC | Δ PR-AUC | p | ROC-AUC | Δ ROC-AUC | p |", "|---|---|---|---|---|---|---|"]
    for k, r in o["ablation_stage1"].items():
        if k == "all six inputs":
            continue
        t, u = r["test"]["pr_auc"], r["test"]["roc_auc"]
        L.append(f"| {k.replace('without ', '')} | {np.mean(r['scores']['pr_auc']):.4f} | {t['mean_diff']:+.4f} | {t['p_value']:.3f} | "
                 f"{np.mean(r['scores']['roc_auc']):.4f} | {u['mean_diff']:+.4f} | {u['p_value']:.3f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
