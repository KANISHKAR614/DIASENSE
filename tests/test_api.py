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


def test_deployed_threshold_matches_evaluation():
    """The API's decision threshold must be the exact one used to compute the reported metrics."""
    import json
    rep = json.loads((C.REPORTS / "metrics.json").read_text())
    dep = json.loads((C.ARTIFACTS / "deployment.json").read_text())
    for s, info in dep["stages"].items():
        assert info["threshold"] == rep["models"][info["key"]]["cv"]["f1_threshold_from_oof"]
