"""End-to-end DiaSense pipeline: audit -> clean -> split -> EDA -> feature experiment ->
tune + cross-validate 5 model families x 2 stages -> held-out evaluation -> calibration ->
Stage 1 vs Stage 2 statistics -> explainability -> deployable artifacts.

Every number written to reports/ is produced by this script. Run:
    python scripts/train.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from diasense import config as C
from diasense import data as D
from diasense import eda, leakage_report
from diasense.evaluation import best_f1_threshold, curves, mcnemar, metrics, paired_bootstrap
from diasense.explain import shapley_values
from diasense.features import build_pipeline
from diasense.plots import shap_summary_figure

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"model__C": [0.1, 1.0, 10.0]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=C.SEED),
                      {"model__max_depth": [4, 8, 12], "model__min_samples_leaf": [20, 100]}),
    "Random Forest": (RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=C.SEED),
                      {"model__max_depth": [10, 16], "model__min_samples_leaf": [5, 20]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(max_iter=300, random_state=C.SEED),
                          {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31]}),
    "Neural Network (MLP)": (MLPClassifier(max_iter=300, early_stopping=True, random_state=C.SEED),
                             {"model__hidden_layer_sizes": [(32, 16), (64, 32)],
                              "model__alpha": [1e-4, 1e-3]}),
}

r4 = lambda d: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def main():
    C.ARTIFACTS.mkdir(exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                              "pandas": pd.__version__, "numpy": np.__version__}}

    # 1. Audit, clean, split -------------------------------------------------
    raw = D.load_raw()
    report["dataset"] = {"source": f"kaggle:{C.KAGGLE_DATASET}", "sha256": D.sha256(C.RAW_CSV),
                         "audit": D.audit(raw)}
    df, clean_info = D.clean(raw)
    report["dataset"]["cleaning"] = clean_info
    X_tr, X_te, y_tr, y_te = D.split(df)
    report["dataset"]["split"] = {"train": len(X_tr), "test": len(X_te),
                                  "train_positive_rate": float(y_tr.mean()),
                                  "test_positive_rate": float(y_te.mean()),
                                  "seed": C.SEED, "test_size": C.TEST_SIZE}
    log(f"data: {len(raw)} raw, {len(df)} after dedupe, train={len(X_tr)} test={len(X_te)}")

    # 2. EDA (training split only) ------------------------------------------
    report["eda"] = eda.run(X_tr.assign(**{C.TARGET: y_tr}))
    (C.REPORTS / "eda_charts.json").write_text(json.dumps(eda.chart_data(X_tr.assign(**{C.TARGET: y_tr})), indent=1))
    log("EDA figures written")

    cv5 = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    cv3 = StratifiedKFold(3, shuffle=True, random_state=C.SEED)

    # 3. Feature-engineering experiment (raw vs engineered, CV on train) -------
    fe = {}
    for stage in (1, 2):
        for name in ("Logistic Regression", "Decision Tree"):
            est = MODELS[name][0]
            row = {}
            for eng in (False, True):
                cvr = cross_validate(build_pipeline(stage, clone(est), engineered=eng), X_tr, y_tr, cv=cv5,
                                     scoring=["roc_auc", "average_precision"], n_jobs=-1)
                row["engineered" if eng else "raw"] = {
                    "roc_auc_mean": float(cvr["test_roc_auc"].mean()),
                    "pr_auc_mean": float(cvr["test_average_precision"].mean()),
                    "pr_auc_std": float(cvr["test_average_precision"].std())}
            fe[f"stage{stage}|{name}"] = row
    report["feature_engineering_experiment"] = fe
    log("feature-engineering experiment done")

    # 4. Tune + CV + held-out test for every model x stage -------------------
    results, fitted, test_probs, oof_probs = {}, {}, {}, {}
    for stage in (1, 2):
        for name, (est, grid) in MODELS.items():
            t = time.time()
            gs = GridSearchCV(build_pipeline(stage, clone(est)), grid, cv=cv3, scoring="average_precision",
                              n_jobs=-1 if name != "Random Forest" else 1)
            gs.fit(X_tr, y_tr)
            best = gs.best_estimator_
            oof = cross_val_predict(clone(best), X_tr, y_tr, cv=cv5, method="predict_proba",
                                    n_jobs=-1 if name != "Random Forest" else 1)[:, 1]
            fold_scores = [(roc_auc_score(y_tr.iloc[te], oof[te]), average_precision_score(y_tr.iloc[te], oof[te]))
                           for _, te in cv5.split(X_tr, y_tr)]
            thr = best_f1_threshold(y_tr.to_numpy(), oof)
            p_te = best.predict_proba(X_te)[:, 1]
            key = f"stage{stage}|{name}"
            results[key] = {
                "stage": stage, "model": name,
                "best_params": {k.replace("model__", ""): (list(v) if isinstance(v, tuple) else v)
                                for k, v in gs.best_params_.items()},
                "cv": {"roc_auc_mean": float(np.mean([s[0] for s in fold_scores])),
                       "roc_auc_std": float(np.std([s[0] for s in fold_scores])),
                       "pr_auc_mean": float(np.mean([s[1] for s in fold_scores])),
                       "pr_auc_std": float(np.std([s[1] for s in fold_scores])),
                       "f1_threshold_from_oof": thr},
                "test_at_0.5": r4(metrics(y_te, p_te, 0.5)),
                "test_at_cv_threshold": r4(metrics(y_te, p_te, thr)),
                "curves": curves(y_te.to_numpy(), p_te),
                "train_seconds": round(time.time() - t, 1),
            }
            fitted[key], test_probs[key], oof_probs[key] = best, p_te, oof
            m = results[key]["test_at_cv_threshold"]
            log(f"{key}: CV PR-AUC={results[key]['cv']['pr_auc_mean']:.4f} | test ROC={m['roc_auc']:.4f} "
                f"PR={m['pr_auc']:.4f} F1={m['f1']:.4f} ({results[key]['train_seconds']}s)")
    report["models"] = results

    # 5. Model selection on CV (never on test) -------------------------------
    selected = {}
    for stage in (1, 2):
        keys = [k for k in results if results[k]["stage"] == stage]
        selected[stage] = max(keys, key=lambda k: results[k]["cv"]["pr_auc_mean"])
    report["selected"] = {str(s): selected[s] for s in selected}
    log(f"selected: {selected}")

    # 6. Calibration analysis of selected models ------------------------------
    calib = {}
    for stage, key in selected.items():
        cal = CalibratedClassifierCV(clone(fitted[key]), method="isotonic", cv=cv5)
        cal.fit(X_tr, y_tr)
        p_cal = cal.predict_proba(X_te)[:, 1]
        calib[key] = {"uncalibrated": r4({k: metrics(y_te, test_probs[key])[k] for k in ("brier", "ece", "roc_auc")}),
                      "isotonic": r4({k: metrics(y_te, p_cal)[k] for k in ("brier", "ece", "roc_auc")}),
                      "isotonic_curve": curves(y_te.to_numpy(), p_cal)["calibration"]}
    report["calibration"] = calib
    log("calibration analysis done")

    # 7. Stage 1 vs Stage 2 on identical test records -------------------------
    k1, k2 = selected[1], selected[2]
    t1 = results[k1]["cv"]["f1_threshold_from_oof"]
    t2 = results[k2]["cv"]["f1_threshold_from_oof"]
    y_np = y_te.to_numpy()
    pred1, pred2 = (test_probs[k1] >= t1).astype(int), (test_probs[k2] >= t2).astype(int)
    rule = ((X_te.HbA1c_level >= 6.5) | (X_te.blood_glucose_level >= 200)).astype(int).to_numpy()
    reclass = pd.crosstab(pred1, pred2).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    report["stage_comparison"] = {
        "test_records": int(len(y_te)), "same_records": True,
        "stage1": k1, "stage2": k2,
        "mcnemar": mcnemar(y_np, pred1, pred2),
        "paired_bootstrap": paired_bootstrap(y_np, test_probs[k1], test_probs[k2]),
        "reclassification_stage1_rows_stage2_cols": reclass.to_numpy().tolist(),
        # Weak reference only: many non-diabetic records sit exactly on these ADA values. The leakage-controlled
        # comparison (data-derived rule, shared-range records) is in reports/leakage_evaluation.md.
        "clinical_rule_baseline_HbA1c_ge_6.5_or_glucose_ge_200": r4(
            {k: v for k, v in metrics(y_np, rule.astype(float), 0.5).items()
             if k not in ("roc_auc", "pr_auc", "brier", "ece")}),
    }
    log("stage comparison done")

    # 8. Explainability --------------------------------------------------------
    bg = X_tr.sample(50, random_state=C.SEED)
    bg.to_csv(C.ARTIFACTS / "shap_background.csv", index=False)
    expl = {}
    rng = np.random.default_rng(C.SEED)
    sample_idx = rng.choice(len(X_te), 200, replace=False)
    for stage, key in selected.items():
        feats = C.STAGE_FEATURES[stage]
        model = fitted[key]
        f = lambda d, m=model, ft=feats: m.predict_proba(d[ft])[:, 1]
        rows = X_te.iloc[sample_idx]
        sv = np.array([[shapley_values(f, r, bg, feats)["contributions"][c] for c in feats]
                       for r in rows.to_dict("records")])
        perm = permutation_importance(model, X_te[feats].iloc[:5000], y_te.iloc[:5000], scoring="average_precision",
                                      n_repeats=5, random_state=C.SEED, n_jobs=-1)
        expl[key] = {
            "features": feats,
            "mean_abs_shap": dict(zip(feats, np.abs(sv).mean(0).round(5).tolist())),
            "permutation_importance_pr_auc": dict(zip(feats, perm.importances_mean.round(5).tolist())),
            "shap_sample_size": int(len(rows)), "background_size": int(len(bg)),
        }
        shap_summary_figure(sv, rows, feats, f"Stage {stage} SHAP summary — {results[key]['model']}",
                            C.FIGURES / f"shap_summary_stage{stage}.png")
    report["explainability"] = expl

    # Cross-check our exact Shapley values against the shap library on a few records.
    try:
        import shap
        key, feats = selected[2], C.STAGE_FEATURES[2]
        model = fitted[key]
        codes = {c: {v: i for i, v in enumerate(sorted(df[c].unique()))} for c in C.CATEGORICAL}
        inv = {c: {i: v for v, i in m.items()} for c, m in codes.items()}
        enc = lambda d: d[feats].replace(codes).astype(float).to_numpy()

        def f_num(a):
            d = pd.DataFrame(a, columns=feats)
            for c in C.CATEGORICAL:
                d[c] = d[c].round().astype(int).map(inv[c])
            return model.predict_proba(d)[:, 1]

        ex = shap.explainers.Exact(f_num, shap.maskers.Independent(enc(bg), max_samples=len(bg)))
        recs = X_te.iloc[:3]
        lib = ex(enc(recs)).values
        ours = np.array([[shapley_values(lambda d: model.predict_proba(d[feats])[:, 1], r, bg, feats)
                          ["contributions"][c] for c in feats] for r in recs.to_dict("records")])
        report["shap_library_crosscheck"] = {"shap_version": shap.__version__, "records": 3,
                                             "max_abs_difference": float(np.abs(lib - ours).max())}
        log(f"shap cross-check max diff = {np.abs(lib - ours).max():.2e}")
    except Exception as e:  # noqa: BLE001 - reported, not hidden
        report["shap_library_crosscheck"] = {"error": repr(e)}
        log(f"shap cross-check failed: {e!r}")

    # 9. Figures: ROC/PR/calibration/confusion ---------------------------------
    for stage in (1, 2):
        keys = [k for k in results if results[k]["stage"] == stage]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
        for k in keys:
            c = results[k]["curves"]
            axes[0].plot(c["roc"]["fpr"], c["roc"]["tpr"], label=f"{results[k]['model']} ({results[k]['test_at_0.5']['roc_auc']:.3f})")
            axes[1].plot(c["pr"]["recall"], c["pr"]["precision"], label=f"{results[k]['model']} ({results[k]['test_at_0.5']['pr_auc']:.3f})")
            axes[2].plot(c["calibration"]["mean_predicted"], c["calibration"]["fraction_positive"], marker="o", ms=3,
                         label=f"{results[k]['model']} (Brier {results[k]['test_at_0.5']['brier']:.4f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=0.7)
        axes[2].plot([0, 1], [0, 1], "k--", lw=0.7)
        for ax, t in zip(axes, ["ROC (test)", "Precision-Recall (test)", "Calibration (test)"]):
            ax.set_title(f"Stage {stage}: {t}")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(C.FIGURES / f"curves_stage{stage}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(17, 7))
    for ax, k in zip(axes.ravel(), results):
        cm = results[k]["test_at_cv_threshold"]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(f"S{results[k]['stage']} {results[k]['model']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 10. Persist deployable artifacts ----------------------------------------
    deploy = {"stages": {}, "dataset_sha256": report["dataset"]["sha256"], "generated_at": report["generated_at"],
              "environment": report["environment"]}
    for stage, key in selected.items():
        joblib.dump(fitted[key], C.ARTIFACTS / f"stage{stage}_model.joblib", compress=3)
        deploy["stages"][str(stage)] = {
            "key": key, "model": results[key]["model"], "features": C.STAGE_FEATURES[stage],
            "threshold": results[key]["cv"]["f1_threshold_from_oof"],  # unrounded, as used for evaluation
            "best_params": results[key]["best_params"],
            "test_metrics": {k: v for k, v in results[key]["test_at_cv_threshold"].items()},
        }
    (C.ARTIFACTS / "deployment.json").write_text(json.dumps(deploy, indent=2))

    # 11. Leakage-controlled evaluation of the selected models (same code as scripts/evaluate_leakage.py)
    leakage_report.write(leakage_report.build_report(raw, {s: fitted[k] for s, k in selected.items()}, deploy,
                                                     report["dataset"]["sha256"]))
    log("leakage-controlled evaluation written")
    report["runtime_seconds"] = round(time.time() - T0, 1)
    (C.REPORTS / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    write_markdown(report)
    log("done")


def write_markdown(rep):
    L = ["# DiaSense — Generated Results", "",
         f"Generated by `scripts/train.py` at {rep['generated_at']} (runtime {rep['runtime_seconds']} s). "
         "All values are computed on the real Kaggle dataset; do not edit by hand.", "",
         f"Dataset SHA-256: `{rep['dataset']['sha256']}`", "",
         "## Data", "", "```", json.dumps(rep["dataset"]["cleaning"]), json.dumps(rep["dataset"]["split"]), "```", "",
         "## Held-out test metrics (threshold = F1-optimal on training out-of-fold predictions)", "",
         "| Stage | Model | CV PR-AUC (mean±sd) | Thr | Acc | Prec | Recall | Spec | F1 | ROC-AUC | PR-AUC | Brier |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rep["models"].items():
        m = r["test_at_cv_threshold"]
        L.append(f"| {r['stage']} | {r['model']} | {r['cv']['pr_auc_mean']:.4f}±{r['cv']['pr_auc_std']:.4f} | "
                 f"{m['threshold']:.3f} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                 f"{m['specificity']:.4f} | {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['brier']:.4f} |")
    L += ["", "## Held-out test metrics at threshold 0.5", "",
          "| Stage | Model | Acc | Prec | Recall | Spec | F1 |", "|---|---|---|---|---|---|---|"]
    for k, r in rep["models"].items():
        m = r["test_at_0.5"]
        L.append(f"| {r['stage']} | {r['model']} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
                 f"{m['specificity']:.4f} | {m['f1']:.4f} |")
    L += ["", "## Selected models (by CV PR-AUC on training data)", "", "```", json.dumps(rep["selected"], indent=2), "```",
          "", "## Feature-engineering experiment (5-fold CV on training data)", "", "```",
          json.dumps(rep["feature_engineering_experiment"], indent=2), "```",
          "", "## Calibration (selected models, test set)", "", "```",
          json.dumps({k: {a: b for a, b in v.items() if a != "isotonic_curve"} for k, v in rep["calibration"].items()}, indent=2),
          "```", "", "## Stage 1 vs Stage 2 (identical held-out records)", "", "```",
          json.dumps(rep["stage_comparison"], indent=2), "```",
          "", "## Explainability (selected models)", "", "```", json.dumps(rep["explainability"], indent=2), "```",
          "", "## SHAP library cross-check", "", "```", json.dumps(rep["shap_library_crosscheck"]), "```",
          "", "## Leakage audit", "", "```", json.dumps(rep["dataset"]["audit"]["leakage_audit"], indent=2), "```"]
    (C.REPORTS / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
