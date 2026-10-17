"""Loading, auditing, cleaning and splitting the Kaggle diabetes prediction dataset."""
from __future__ import annotations

import hashlib

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

DOWNLOAD_HELP = (
    f"Dataset not found at {C.RAW_CSV}.\n"
    f"Download the official Kaggle dataset '{C.KAGGLE_DATASET}':\n"
    f"  kaggle datasets download -d {C.KAGGLE_DATASET} -p data/raw --unzip\n"
    "or manually from https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset\n"
    "and save it as data/raw/diabetes_prediction_dataset.csv"
)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(DOWNLOAD_HELP)
    df = pd.read_csv(path)
    missing = set(C.EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected schema; missing columns: {sorted(missing)}")
    return df[C.EXPECTED_COLUMNS]


def audit(df: pd.DataFrame) -> dict:
    """Data-quality audit. Everything here is computed, never hard-coded."""
    num = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
    pos = df[df[C.TARGET] == 1]
    neg = df[df[C.TARGET] == 0]
    hba_rule = df["HbA1c_level"] > neg["HbA1c_level"].max()
    glu_rule = df["blood_glucose_level"] > neg["blood_glucose_level"].max()
    # Lab values seen only on non-diabetic records (the other side of the leakage).
    neg_only = {f: sorted(set(neg[f]) - set(pos[f])) for f in ("HbA1c_level", "blood_glucose_level")}
    low_rule = df["HbA1c_level"].isin(neg_only["HbA1c_level"]) | df["blood_glucose_level"].isin(neg_only["blood_glucose_level"])
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items()},
        "exact_duplicates": int(df.duplicated().sum()),
        "target_counts": {str(k): int(v) for k, v in df[C.TARGET].value_counts().items()},
        "positive_rate": float(df[C.TARGET].mean()),
        "categorical_levels": {c: {str(k): int(v) for k, v in df[c].value_counts().items()} for c in C.CATEGORICAL},
        "numeric_summary": df[num].describe().round(3).to_dict(),
        "minors_under_18": int((df["age"] < 18).sum()),
        "bmi_over_60": int((df["bmi"] > 60).sum()),
        "smoking_no_info_rate": float((df["smoking_history"] == "No Info").mean()),
        "leakage_audit": {
            "max_HbA1c_among_non_diabetic": float(neg["HbA1c_level"].max()),
            "max_glucose_among_non_diabetic": float(neg["blood_glucose_level"].max()),
            "records_above_either_threshold": int((hba_rule | glu_rule).sum()),
            "positives_explained_by_threshold_rule": int((hba_rule | glu_rule)[df[C.TARGET] == 1].sum()),
            "total_positives": int(len(pos)),
            "non_diabetic_only_values": neg_only,
            "records_with_non_diabetic_only_value": int(low_rule.sum()),
            "positives_with_non_diabetic_only_value": int(low_rule[df[C.TARGET] == 1].sum()),
            "note": (
                "Lab values occur either with both labels or with only one: values above the non-diabetic maximum "
                "only on diabetic records, and the values in non_diabetic_only_values only on non-diabetic records. "
                "(That records above the non-diabetic maximum are diabetic is true by construction; the evidence is "
                "how many records fall in the single-label regions on both sides.) Stage 2 is therefore exploratory; "
                "Stage 1 never sees laboratory features. See reports/leakage_evaluation.md."
            ),
        },
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop exact duplicates *before* splitting so no identical record appears in both train and test.

    'No Info' smoking history is kept as an explicit category (informative missingness);
    'Other' gender (very rare) is kept. Ages < 18 and high BMI values are plausible and retained.
    """
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, {"rows_before": before, "duplicates_removed": before - len(df), "rows_after": len(df)}


def split(df: pd.DataFrame):
    """One frozen stratified split shared by Stage 1 and Stage 2 (identical held-out records)."""
    X = df.drop(columns=[C.TARGET])
    y = df[C.TARGET]
    return train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
