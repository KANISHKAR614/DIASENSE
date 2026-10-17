import json

import pytest
from fastapi.testclient import TestClient

from diasense import config as C
from diasense.api import app

pytestmark = pytest.mark.skipif(not (C.ARTIFACTS / "deployment.json").exists(),
                                reason="model artifacts not trained")
client = TestClient(app)

BASE = {"age": 52, "gender": "Female", "bmi": 31.5, "hypertension": 0, "heart_disease": 0,
        "smoking_history": "never"}
LABS = {"HbA1c_level": 6.1, "blood_glucose_level": 145}


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["models_loaded"] is True
    assert r.json()["reports"] == {n: (C.REPORTS / f"{n}.json").exists() for n in
                                   ("metrics", "leakage_evaluation", "uncertainty_evaluation", "feature_experiment", "eda_charts")}


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "DiaSense" in r.text


@pytest.mark.parametrize("stage,inputs", [(1, BASE), (2, {**BASE, **LABS})])
def test_predict_with_explanation(stage, inputs):
    r = client.post("/api/predict", json={"stage": stage, "inputs": inputs})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability"] <= 1
    ex = body["explanation"]
    assert set(ex["contributions"]) == set(C.STAGE_FEATURES[stage])
    assert ex["base_value"] + sum(ex["contributions"].values()) == pytest.approx(body["probability"], abs=1e-6)


def test_assess_both_stages():
    r = client.post("/api/assess", json={**BASE, **LABS}).json()
    assert r["stage2"] is not None
    assert r["change"] == pytest.approx(r["stage2"]["probability"] - r["stage1"]["probability"])


def test_assess_stage1_only():
    r = client.post("/api/assess", json=BASE).json()
    assert r["stage2"] is None


def test_high_glycemic_values_raise_stage2_risk():
    low = client.post("/api/predict", json={"stage": 2, "inputs": {**BASE, "HbA1c_level": 4.5, "blood_glucose_level": 90}, "explain": False}).json()
    high = client.post("/api/predict", json={"stage": 2, "inputs": {**BASE, "HbA1c_level": 8.8, "blood_glucose_level": 280}, "explain": False}).json()
    assert high["probability"] > low["probability"]


@pytest.mark.parametrize("bad", [
    {**BASE, "age": 150},
    {**BASE, "bmi": 3},
    {**BASE, "gender": "Unknown"},
    {**BASE, "smoking_history": "sometimes"},
    {**BASE, "hypertension": 2},
    {**BASE, "HbA1c_level": 6.0},                 # only one lab value
    {**BASE, "unexpected": 1},
    {k: v for k, v in BASE.items() if k != "age"},
])
def test_validation_errors(bad):
    assert client.post("/api/assess", json=bad).status_code == 422


@pytest.mark.parametrize("field,literal", [("age", "NaN"), ("bmi", "Infinity"), ("HbA1c_level", "-Infinity")])
def test_non_finite_numbers_are_422_not_500(field, literal):
    """Python's JSON parser accepts NaN/Infinity; the error response used to crash with HTTP 500."""
    body = json.dumps({**BASE, **LABS, field: 0.0}).replace(f'"{field}": 0.0', f'"{field}": {literal}')
    r = client.post("/api/assess", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", field] and "finite" in r.json()["detail"][0]["msg"]


def test_stage2_requires_labs():
    r = client.post("/api/predict", json={"stage": 2, "inputs": BASE})
    assert r.status_code == 422 and "HbA1c" in r.text


def test_what_if():
    r = client.post("/api/what-if", json={"stage": 2, "inputs": {**BASE, **LABS}, "changes": {"bmi": 24.0}})
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["modified_record"]["bmi"] == 24.0
    assert b["delta"] == pytest.approx(b["new_probability"] - b["original_probability"])


def test_what_if_rejects_invalid_change():
    r = client.post("/api/what-if", json={"stage": 1, "inputs": BASE, "changes": {"HbA1c_level": 7}})
    assert r.status_code == 422
    r = client.post("/api/what-if", json={"stage": 1, "inputs": BASE, "changes": {"bmi": 500}})
    assert r.status_code == 422


def test_sweep():
    r = client.post("/api/sweep", json={"stage": 1, "inputs": BASE, "feature": "bmi", "points": 10})
    assert r.status_code == 200 and len(r.json()["probabilities"]) == 10
    r = client.post("/api/sweep", json={"stage": 1, "inputs": BASE, "feature": "HbA1c_level"})
    assert r.status_code == 422


def test_metrics_endpoint():
    m = client.get("/api/metrics").json()
    assert len(m["models"]) == 10
    assert m["stage_comparison"]["same_records"] is True


def test_stage2_is_exploratory_and_stage1_has_no_lab_warnings():
    r = client.post("/api/assess", json={**BASE, **LABS}).json()
    assert r["stage1"]["exploratory"] is False and r["stage1"]["warnings"] == []
    assert r["stage2"]["exploratory"] is True
    assert r["stage2"]["warnings"] == []          # 6.1 % and 145 mg/dL are shared-range training values


@pytest.mark.parametrize("labs,expected", [
    ({"HbA1c_level": 6.7, "blood_glucose_level": 145}, [("out_of_training_distribution", "HbA1c_level")]),
    ({"HbA1c_level": 6.1, "blood_glucose_level": 142}, [("out_of_training_distribution", "blood_glucose_level")]),
    ({"HbA1c_level": 7.0, "blood_glucose_level": 145}, [("single_label_value", "HbA1c_level")]),
    ({"HbA1c_level": 6.1, "blood_glucose_level": 158}, [("single_label_value", "blood_glucose_level")]),
    ({"HbA1c_level": 5.0, "blood_glucose_level": 210}, [("single_label_value", "HbA1c_level"),
                                                        ("out_of_training_distribution", "blood_glucose_level")]),
    ({"HbA1c_level": 7.0, "blood_glucose_level": 158}, [("single_label_value", "HbA1c_level"),
                                                        ("single_label_value", "blood_glucose_level"),
                                                        ("contradictory_combination", None)]),
])
def test_stage2_lab_warnings(labs, expected):
    r = client.post("/api/predict", json={"stage": 2, "inputs": {**BASE, **labs}, "explain": False}).json()
    assert [(w["type"], w["feature"]) for w in r["warnings"]] == expected
    assert all("certain" not in w["message"] or "not medical certainty" in w["message"] for w in r["warnings"])


def test_what_if_and_sweep_flag_unseen_lab_values():
    w = client.post("/api/what-if", json={"stage": 2, "inputs": {**BASE, **LABS}, "changes": {"HbA1c_level": 6.7}}).json()
    assert w["exploratory"] is True and [x["type"] for x in w["warnings"]] == ["out_of_training_distribution"]
    s = client.post("/api/sweep", json={"stage": 2, "inputs": {**BASE, **LABS}, "feature": "blood_glucose_level", "points": 5}).json()
    assert s["training_values"]["values"] == list(C.LAB_VALUES["blood_glucose_level"])
    assert len(s["training_values"]["probabilities"]) == 18 and "out of training distribution" in s["warning"]
    s1 = client.post("/api/sweep", json={"stage": 1, "inputs": BASE, "feature": "bmi", "points": 5}).json()
    assert "training_values" not in s1 and "warning" not in s1


@pytest.mark.skipif(not (C.REPORTS / "leakage_evaluation.json").exists(), reason="leakage evaluation not generated")
def test_leakage_evaluation_endpoint():
    r = client.get("/api/leakage-evaluation")
    assert r.status_code == 200
    assert set(r.json()["test_evaluation"]["shared_range"]) == {
        "Stage 1 model (primary)", "Stage 2 model (exploratory)", "Stage 1 x lab likelihood ratios (Bayes update)"}


def test_deployed_threshold_matches_evaluation():
    """The API's decision threshold must be the exact one used to compute the reported metrics."""
    import json
    rep = json.loads((C.REPORTS / "metrics.json").read_text())
    dep = json.loads((C.ARTIFACTS / "deployment.json").read_text())
    for s, info in dep["stages"].items():
        assert info["threshold"] == rep["models"][info["key"]]["cv"]["f1_threshold_from_oof"]


@pytest.mark.skipif(not (C.REPORTS / "uncertainty_evaluation.json").exists(), reason="uncertainty evaluation not generated")
def test_uncertainty_endpoint_matches_metrics():
    u = client.get("/api/uncertainty-evaluation").json()
    m = client.get("/api/metrics").json()
    assert u["all_metrics_reproduced"] is True
    for s in ("1", "2"):
        st = u["stages"][s]
        ref = m["models"][m["selected"][s]]["test_at_cv_threshold"]
        assert st["confusion_matrix"] == ref["confusion_matrix"]
        for k, v in st["metrics_ci95"].items():
            if k == "resamples":
                continue
            assert round(v["estimate"], 4) == ref[k] and v["ci95"][0] <= v["estimate"] <= v["ci95"][1]
        bands = st["by_display_band"]
        assert [b["band"] for b in bands] == ["Low", "Moderate", "Elevated", "High"]
        assert sum(b["records"] for b in bands) == u["test_records"] == sum(d["records"] for d in st["by_decile"])
        assert sum(b["positives"] for b in bands) == ref["confusion_matrix"]["tp"] + ref["confusion_matrix"]["fn"]


@pytest.mark.skipif(not (C.REPORTS / "feature_experiment.json").exists(), reason="feature experiment not generated")
def test_feature_experiment_endpoint_reproduces_train_experiment():
    f = client.get("/api/feature-experiment").json()
    m = client.get("/api/metrics").json()
    assert f["reproduces_metrics_json"] is True
    for key, ref in m["feature_engineering_experiment"].items():
        for variant in ("raw", "engineered"):
            got = f["comparisons"][key][variant]["pr_auc"]
            assert len(got) == 5 and sum(got) / 5 == pytest.approx(ref[variant]["pr_auc_mean"], abs=1e-12)
    assert set(f["ablation_stage1"]) == {"all six inputs", *(f"without {x}" for x in C.STAGE1_FEATURES)}


@pytest.mark.parametrize("path", ["/api/metrics", "/api/leakage-evaluation", "/api/uncertainty-evaluation", "/api/feature-experiment",
                                  "/api/eda-charts"])
def test_missing_report_is_503_with_instructions(path, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "REPORTS", tmp_path)
    r = client.get(path)
    assert r.status_code == 503 and "run python scripts/" in r.json()["detail"]


@pytest.mark.skipif(not (C.REPORTS / "eda_charts.json").exists(), reason="EDA chart data not generated")
def test_eda_chart_data_matches_training_split_summary():
    e = client.get("/api/eda-charts").json()
    m = client.get("/api/metrics").json()
    assert e["split"] == "train" and e["records"] == m["dataset"]["split"]["train"]
    for g in ("gender", "smoking_history", "hypertension", "heart_disease"):
        ref = m["eda"]["positive_rate_by_group"][g]
        assert {r["label"]: (r["records"], round(r["rate"], 4)) for r in e["rates"][g]} == \
            {k: (v["count"], v["mean"]) for k, v in ref.items()}
        for r in e["rates"][g]:
            assert r["ci95"][0] <= r["rate"] <= r["ci95"][1]
    for band in ("age_band", "bmi_band"):
        assert [round(r["rate"], 4) for r in e["rates"][band]] == list(m["eda"]["positive_rate_by_group"][band].values())
    for c, d in e["distributions"].items():
        assert [sum(d["counts"][k]) for k in ("0", "1")] == [d["class_records"]["0"], d["class_records"]["1"]]
        assert d["class_records"]["1"] == e["positives"]
    regions = {r["label"]: r["region"] for r in e["rates"]["HbA1c_level"]}
    assert regions["9"] == "diabetic_only" and regions["5"] == "non_diabetic_only" and regions["6.1"] == "shared"
