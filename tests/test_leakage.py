import json

import numpy as np
import pandas as pd
import pytest

from diasense import config as C
from diasense import data as D
from diasense import leakage as L


def toy():
    # HbA1c 9 only diabetic, 4 only non-diabetic, 6 shared; glucose 300 only diabetic, 80 only non-diabetic.
    X = pd.DataFrame({"HbA1c_level": [9, 6, 6, 4, 6, 6], "blood_glucose_level": [140, 300, 140, 140, 80, 140]})
    y = pd.Series([1, 1, 1, 0, 0, 0])
    return X, y


def test_value_sets_and_regions():
    X, y = toy()
    s = L.value_sets(X, y)
    assert s["HbA1c_level"] == {"diabetic_only": [9], "non_diabetic_only": [4], "shared": [6]}
    assert s["blood_glucose_level"] == {"diabetic_only": [300], "non_diabetic_only": [80], "shared": [140]}
    assert L.regions(X, s).tolist() == ["diabetic_only", "diabetic_only", "shared", "non_diabetic_only",
                                        "non_diabetic_only", "shared"]
    contradictory = pd.DataFrame({"HbA1c_level": [9], "blood_glucose_level": [80]})
    assert L.regions(contradictory, s).tolist() == ["conflict"]


def test_evaluate_rule_and_hybrid():
    X, y = toy()
    s = L.value_sets(X, y)
    p1 = np.array([0.2, 0.2, 0.9, 0.9, 0.9, 0.1])
    ev = L.evaluate(X, y, p1, p1, 0.5, 0.5, s)
    rule = ev["all_test"]["Data-derived rule (diabetic-only lab value present)"]
    assert rule["precision"] == 1.0 and rule["confusion_matrix"] == {"tn": 3, "fp": 0, "fn": 1, "tp": 2}
    # hybrid: rows 0,1 -> 1, rows 3,4 -> 0, rows 2,5 keep Stage 1 (0.9, 0.1) -> perfect here
    assert ev["all_test"]["Rule + Stage 1 hybrid"]["f1"] == 1.0
    assert ev["single_label_regions"]["non_diabetic_only"] == {
        "records": 2, "positives": 0, "stage1_flagged": 2, "stage2_flagged": 2, "stage1_accuracy": 0.0, "stage2_accuracy": 0.0}


def test_likelihood_ratios_and_bayes_update():
    # HbA1c 6 is shared: P(6 | diabetic) = 1, P(6 | non-diabetic) = 0.5 -> ratio 2; 5 is non-diabetic-only (no ratio)
    X2 = pd.DataFrame({"HbA1c_level": [6, 6, 6, 5], "blood_glucose_level": [140] * 4}); y2 = pd.Series([1, 1, 0, 0])
    lrs2 = L.likelihood_ratios(X2, y2, L.value_sets(X2, y2))
    assert lrs2 == {"HbA1c_level": {"6": 2.0}, "blood_glucose_level": {"140": 1.0}}
    p = L.bayes_update(np.array([0.5, 0.2]), pd.DataFrame({"HbA1c_level": [6, 7], "blood_glucose_level": [140, 140]}), lrs2)
    assert p[0] == pytest.approx(2 / 3) and p[1] == pytest.approx(0.2)      # unknown value 7 -> ratio 1


def test_conditional_independence_and_stage1_subsets():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"gender": rng.choice(["Female", "Male"], n), "age": rng.uniform(1, 80, n).round(),
                       "hypertension": rng.integers(0, 2, n), "heart_disease": rng.integers(0, 2, n),
                       "smoking_history": rng.choice(["never", "current"], n), "bmi": rng.choice([C.IMPUTED_BMI, 30.0], n),
                       "diabetes": rng.integers(0, 2, n)})
    df["HbA1c_level"] = np.where(df.diabetes == 1, rng.choice([6.0, 7.0], n), rng.choice([4.0, 6.0], n))
    df["blood_glucose_level"] = np.where(df.age > 40, 200, 100)          # depends on a Stage-1 feature
    ci = L.conditional_independence(df)
    assert ci["n_tests"] == 26 and ci["significant_after_bonferroni"] >= 2   # glucose ~ age in both classes
    X, y = df.drop(columns="diabetes"), df.diabetes
    sub = L.stage1_subsets(X.iloc[:300], X.iloc[300:], y.iloc[300:], rng.uniform(size=300))
    assert sub["bmi_recorded"]["records"] + sub[f"bmi_{C.IMPUTED_BMI}_imputed"]["records"] == 300
    assert sub["stage1_inputs_also_in_train"]["records"] + sub["stage1_inputs_not_in_train"]["records"] == 300


needs_csv = pytest.mark.skipif(not C.RAW_CSV.exists(), reason="dataset not downloaded")


@needs_csv
def test_lab_constants_match_dataset():
    raw = D.load_raw()
    sets = L.value_sets(raw, raw[C.TARGET])
    for f in L.LABS:
        assert sorted(raw[f].unique().tolist()) == list(C.LAB_VALUES[f])
        for side in ("diabetic_only", "non_diabetic_only"):
            assert sets[f][side] == list(C.SINGLE_LABEL_LAB_VALUES[f][side])
    assert raw.bmi.mode()[0] == C.IMPUTED_BMI


@needs_csv
@pytest.mark.skipif(not (C.REPORTS / "leakage_evaluation.json").exists(), reason="leakage evaluation not generated")
def test_leakage_report_matches_saved_models():
    """Every number in reports/leakage_evaluation.json must be reproducible from the saved models."""
    import joblib
    rep = json.loads((C.REPORTS / "leakage_evaluation.json").read_text())
    dep = json.loads((C.ARTIFACTS / "deployment.json").read_text())
    df, _ = D.clean(D.load_raw())
    X_tr, X_te, y_tr, y_te = D.split(df)
    p = {s: joblib.load(C.ARTIFACTS / f"stage{s}_model.joblib").predict_proba(X_te[C.STAGE_FEATURES[s]])[:, 1]
         for s in (1, 2)}
    sets = L.value_sets(X_tr, y_tr)
    lrs = L.likelihood_ratios(X_tr, y_tr, sets)
    got = L.evaluate(X_te, y_te, p[1], p[2], dep["stages"]["1"]["threshold"], dep["stages"]["2"]["threshold"], sets, lrs)
    assert json.loads(json.dumps(got)) == rep["test_evaluation"]
    assert rep["shared_value_likelihood_ratios_train"] == lrs
    assert rep["stage1_robustness_test"] == L.stage1_subsets(X_tr, X_te, y_te, p[1])
    assert rep["conditional_independence_raw"] == L.conditional_independence(D.load_raw())
    assert rep["counts"]["test"] == L.region_counts(X_te, y_te, rep["value_sets_full_data"])
    # Headline facts quoted in README / UI
    assert rep["test_evaluation"]["rule_reconstructs_labels"]["exceptions"] == 0
    assert rep["conditional_independence_raw"]["significant_after_bonferroni"] == 0
    assert rep["dataset_sha256"] == dep["dataset_sha256"]
