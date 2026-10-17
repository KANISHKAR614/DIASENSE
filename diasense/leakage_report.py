"""Builds reports/leakage_evaluation.{json,md} from a dataset and fitted Stage 1 / Stage 2 models.

Used by scripts/evaluate_leakage.py (saved models, read-only) and by scripts/train.py (freshly trained
models), so both produce the same controlled evaluation. Every number is computed here.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from . import config as C
from . import data as D
from . import leakage as L

# Example patient from the dashboard's default form, used to show how Stage 2 responds to lab values.
PROBE = {"age": 52, "gender": "Female", "bmi": 31.5, "hypertension": 0, "heart_disease": 0,
         "smoking_history": "never", "HbA1c_level": 6.1, "blood_glucose_level": 145}
PROBE_VALUES = {"HbA1c_level": [5.0, 5.3, 5.6, 5.7, 6.0, 6.3, 6.5, 6.6, 6.7, 6.8],
                "blood_glucose_level": [100, 126, 145, 150, 155, 157, 158, 159, 160, 180, 200, 210, 220]}


def build_report(raw: pd.DataFrame, models: dict, deploy: dict, sha: str) -> dict:
    """`models` maps 1/2 to fitted pipelines; `deploy` is artifacts/deployment.json's content."""
    df, _ = D.clean(raw)
    X_tr, X_te, y_tr, y_te = D.split(df)
    full_sets = L.value_sets(raw, raw[C.TARGET])
    train_sets = L.value_sets(X_tr, y_tr)
    lrs = L.likelihood_ratios(X_tr, y_tr, train_sets)
    p1 = models[1].predict_proba(X_te[C.STAGE_FEATURES[1]])[:, 1]
    p2 = models[2].predict_proba(X_te[C.STAGE_FEATURES[2]])[:, 1]
    t1, t2 = deploy["stages"]["1"]["threshold"], deploy["stages"]["2"]["threshold"]

    probe = {}
    for f, vals in PROBE_VALUES.items():
        d = pd.DataFrame([{**PROBE, f: v} for v in vals])[C.STAGE_FEATURES[2]]
        probe[f] = [{"value": v, "in_training_data": v in C.LAB_VALUES[f],
                     "stage2_probability": round(float(p), 4)} for v, p in zip(vals, models[2].predict_proba(d)[:, 1])]

    imputed = raw.bmi == C.IMPUTED_BMI
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_sha256": sha,
        "models": {s: deploy["stages"][s]["key"] for s in ("1", "2")},
        "value_sets_full_data": full_sets,
        "value_sets_train_split": train_sets,
        "train_sets_equal_full_data_sets": train_sets == full_sets,
        "config_constants_match_data": {
            f: {"observed": sorted(raw[f].unique().tolist()) == sorted(C.LAB_VALUES[f]),
                "single_label": all(full_sets[f][k] == sorted(C.SINGLE_LABEL_LAB_VALUES[f][k])
                                    for k in ("diabetic_only", "non_diabetic_only"))} for f in L.LABS},
        "counts": {
            "raw": L.region_counts(raw, raw[C.TARGET], full_sets),
            "deduplicated": L.region_counts(df, df[C.TARGET], full_sets),
            "train": L.region_counts(X_tr, y_tr, full_sets),
            "test": L.region_counts(X_te, y_te, full_sets),
        },
        "shared_range_positive_rate_by_value_raw": L.shared_range_rates(raw, raw[C.TARGET], full_sets),
        "conditional_independence_raw": L.conditional_independence(raw),
        "shared_value_likelihood_ratios_train": lrs,
        "test_evaluation": L.evaluate(X_te, y_te, p1, p2, t1, t2, train_sets, lrs),
        "stage1_robustness_test": L.stage1_subsets(X_tr, X_te, y_te, p1),
        "imputed_bmi_raw": {"value": C.IMPUTED_BMI, "records": int(imputed.sum()),
                            "share": round(float(imputed.mean()), 4),
                            "positive_rate_imputed": round(float(raw[C.TARGET][imputed].mean()), 4),
                            "positive_rate_recorded": round(float(raw[C.TARGET][~imputed].mean()), 4)},
        "stage2_probe": {"patient": PROBE, "responses": probe},
    }


def write(report: dict):
    (C.REPORTS / "leakage_evaluation.json").write_text(json.dumps(report, indent=2))
    (C.REPORTS / "leakage_evaluation.md").write_text(markdown(report))


def _table(rows: dict, cols) -> list[str]:
    fmt = lambda v: "—" if v is None else f"{v:.4f}"
    out = ["| Method | n | positives | " + " | ".join(cols) + " | TP | FP | FN | TN |",
           "|---|---|---|" + "---|" * (len(cols) + 4)]
    for name, m in rows.items():
        cm = m["confusion_matrix"]
        out.append(f"| {name} | {m['records']:,} | {m['positives']:,} | " + " | ".join(fmt(m[k]) for k in cols)
                   + f" | {cm['tp']:,} | {cm['fp']:,} | {cm['fn']:,} | {cm['tn']:,} |")
    return out


def markdown(rep: dict) -> str:
    c, ev = rep["counts"], rep["test_evaluation"]
    cols = ["roc_auc", "pr_auc", "f1", "precision", "recall", "specificity", "threshold"]
    ci, rr = rep["conditional_independence_raw"], ev["rule_reconstructs_labels"]
    L_ = ["# DiaSense — Leakage-controlled evaluation", "",
          f"Generated at {rep['generated_at']} from the models {rep['models']['1']} and {rep['models']['2']} "
          "(scripts/evaluate_leakage.py uses the saved models; no model is trained). Do not edit by hand.", "",
          f"Dataset SHA-256: `{rep['dataset_sha256']}`", "",
          "## 1. Single-label lab values", "",
          "| Feature | Diabetic-only values | Non-diabetic-only values |", "|---|---|---|"]
    for f, s in rep["value_sets_full_data"].items():
        L_.append(f"| {f} | {', '.join(map(str, s['diabetic_only']))} | {', '.join(map(str, s['non_diabetic_only']))} |")
    L_ += ["", f"Value sets derived from the training split equal those from the full data: "
               f"**{rep['train_sets_equal_full_data_sets']}**.", "",
           "| Data | Records | Positives | Diabetic-only region (records / positives) | Non-diabetic-only region (records / positives) | Shared range (records / positives) |",
           "|---|---|---|---|---|---|"]
    for name, k in (("Raw CSV", "raw"), ("After deduplication", "deduplicated"), ("Train split", "train"), ("Test split", "test")):
        x = c[k]
        L_.append(f"| {name} | {x['records']:,} | {x['positives']:,} | {x['diabetic_only']['records']:,} / {x['diabetic_only']['positives']:,} "
                  f"| {x['non_diabetic_only']['records']:,} / {x['non_diabetic_only']['positives']:,} "
                  f"| {x['shared']['records']:,} / {x['shared']['positives']:,} |")
    L_ += ["", "On the test split, the value sets learned from the training split reconstruct the label in every "
               f"single-label record: exceptions = **{rr['exceptions']}**. The data-derived rule therefore reproduces the "
               "dataset's labelling scheme; it is not an independent clinical baseline.", "",
           "## 2. Why the lab values cannot refine Stage 1 inside the shared range", "",
           f"- Within each class, lab values vs every Stage-1 feature and vs each other: {ci['n_tests']} chi-square tests, "
           f"{ci['significant_at_0.05_uncorrected']} with p < 0.05 uncorrected, **{ci['significant_after_bonferroni']}** "
           f"after Bonferroni (α = {ci['bonferroni_alpha']}). The lab values carry no detectable information beyond the label.",
           "- Likelihood ratios P(value | diabetic) / P(value | non-diabetic) of the shared values (training split):", "", "```",
           json.dumps(rep["shared_value_likelihood_ratios_train"], indent=2), "```",
           "- Shared-range diabetes rate by lab value (raw data):", "", "```",
           json.dumps(rep["shared_range_positive_rate_by_value_raw"], indent=2), "```", "",
           "## 3. Held-out test set: all records", ""]
    L_ += _table(ev["all_test"], cols)
    L_ += ["", "Rules output 0/1, so their ROC-AUC / PR-AUC describe a single operating point. The rule and the hybrid "
               "are diagnostics of the labelling scheme and must not be read as clinical validity.", "",
           f"## 4. Held-out test set: shared-range records only", ""]
    L_ += _table(ev["shared_range"], cols)
    b = ev["shared_range_bootstrap_stage2_minus_stage1"]
    L_ += ["", f"Stage 2 minus Stage 1 on shared-range records, paired bootstrap ({b['resamples']} resamples) 95% CI: "
               f"ΔROC-AUC [{b['roc_auc_diff_ci95'][0]:.4f}, {b['roc_auc_diff_ci95'][1]:.4f}], "
               f"ΔPR-AUC [{b['pr_auc_diff_ci95'][0]:.4f}, {b['pr_auc_diff_ci95'][1]:.4f}].", "",
           "## 5. Held-out test set: single-label regions", "", "```", json.dumps(ev["single_label_regions"], indent=2), "```", "",
           "## 6. Stage 1 robustness (held-out test set)", "",
           "| Subset | Records | Positives | ROC-AUC | PR-AUC |", "|---|---|---|---|---|"]
    for name, m in rep["stage1_robustness_test"].items():
        L_.append(f"| {name} | {m['records']:,} | {m['positives']:,} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} |")
    ib = rep["imputed_bmi_raw"]
    L_ += ["", f"BMI {ib['value']} appears in {ib['records']:,} raw records ({ib['share']:.1%}); diabetes rate "
               f"{ib['positive_rate_imputed']:.4f} there vs {ib['positive_rate_recorded']:.4f} elsewhere.", "",
           "## 7. Stage 2 response to individual lab values (example patient, other inputs fixed)", "",
           "| Feature | Value | In training data | Stage 2 probability |", "|---|---|---|---|"]
    for f, rows in rep["stage2_probe"]["responses"].items():
        for r in rows:
            L_.append(f"| {f} | {r['value']} | {'yes' if r['in_training_data'] else '**no**'} | {r['stage2_probability']:.4f} |")
    return "\n".join(L_) + "\n"
