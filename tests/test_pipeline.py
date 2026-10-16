import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from diasense import config as C
from diasense import data as D
from diasense.evaluation import mcnemar, metrics
from diasense.explain import shapley_values
from diasense.features import FeatureEngineer, build_pipeline


def toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], n), "age": rng.uniform(1, 80, n).round(1),
        "hypertension": rng.integers(0, 2, n), "heart_disease": rng.integers(0, 2, n),
        "smoking_history": rng.choice(C.SMOKING, n), "bmi": rng.uniform(15, 45, n).round(2),
        "HbA1c_level": rng.choice([4.0, 5.7, 6.5, 8.2], n), "blood_glucose_level": rng.choice([90, 140, 200, 260], n),
    })
    df["diabetes"] = ((df.HbA1c_level > 6) & (df.age > 30)).astype(int)
    return df


def test_clean_removes_duplicates():
    df = toy()
    dup = pd.concat([df, df.iloc[:10]])
    out, info = D.clean(dup)
    assert info["duplicates_removed"] >= 10 and not out.duplicated().any()


def test_split_is_stratified_and_deterministic():
    df = D.clean(toy(1000))[0]
    a, b = D.split(df), D.split(df)
    assert a[1].index.equals(b[1].index)
    assert abs(a[2].mean() - a[3].mean()) < 0.02
    assert not set(a[0].index) & set(a[1].index)


def test_stage1_never_sees_lab_values():
    X = toy().drop(columns="diabetes")
    out = FeatureEngineer(stage=1).transform(X)
    assert not {"HbA1c_level", "blood_glucose_level"} & set(out.columns)
    assert not any("hba1c" in c.lower() or "glucose" in c.lower() for c in out.columns)


def test_feature_engineer_is_stateless():
    X = toy().drop(columns="diabetes")
    fe = FeatureEngineer(stage=2)
    a = fe.fit(X.iloc[:50]).transform(X.iloc[200:210])
    b = fe.fit(X.iloc[50:]).transform(X.iloc[200:210])
    pd.testing.assert_frame_equal(a, b)


def test_pipeline_handles_unseen_category():
    df = toy()
    pipe = build_pipeline(1, LogisticRegression(max_iter=500)).fit(df.drop(columns="diabetes"), df.diabetes)
    row = df.drop(columns="diabetes").iloc[[0]].assign(gender="Other")
    assert 0 <= pipe.predict_proba(row)[0, 1] <= 1


def test_shapley_additivity():
    df = toy()
    X, y = df.drop(columns="diabetes"), df.diabetes
    pipe = build_pipeline(2, LogisticRegression(max_iter=500)).fit(X, y)
    feats = C.STAGE_FEATURES[2]
    f = lambda d: pipe.predict_proba(d[feats])[:, 1]
    rec = X.iloc[0].to_dict()
    r = shapley_values(f, rec, X.iloc[:30], feats)
    assert r["base_value"] + sum(r["contributions"].values()) == pytest.approx(r["prediction"], abs=1e-9)
    assert r["prediction"] == pytest.approx(f(pd.DataFrame([rec]))[0], abs=1e-9)


def test_metrics_and_mcnemar():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.1, 0.6, 0.8, 0.4, 0.9, 0.2])
    m = metrics(y, p, 0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["specificity"] == pytest.approx(2 / 3)
    t = mcnemar(y, (p >= 0.5).astype(int), y)
    assert t["a_wrong_b_correct"] == 2 and t["a_correct_b_wrong"] == 0


@pytest.mark.skipif(not C.RAW_CSV.exists(), reason="dataset not downloaded")
def test_real_dataset_schema():
    df = D.load_raw()
    assert list(df.columns) == C.EXPECTED_COLUMNS
    assert len(df) == 100_000
    assert set(df.diabetes.unique()) == {0, 1}
