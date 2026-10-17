"""Central configuration: paths, feature groups, seeds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "diabetes_prediction_dataset.csv"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
WEB = ROOT / "web"

KAGGLE_DATASET = "iammustafatz/diabetes-prediction-dataset"
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "diabetes"
CATEGORICAL = ["gender", "smoking_history"]
STAGE1_FEATURES = ["age", "gender", "bmi", "hypertension", "heart_disease", "smoking_history"]
STAGE2_EXTRA = ["HbA1c_level", "blood_glucose_level"]
STAGE_FEATURES = {1: STAGE1_FEATURES, 2: STAGE1_FEATURES + STAGE2_EXTRA}

GENDERS = ["Female", "Male", "Other"]
SMOKING = ["never", "No Info", "current", "former", "ever", "not current"]

EXPECTED_COLUMNS = [
    "gender", "age", "hypertension", "heart_disease", "smoking_history",
    "bmi", "HbA1c_level", "blood_glucose_level", "diabetes",
]

# Plausible input ranges (match the observed dataset ranges; used for API validation).
RANGES = {
    "age": (0.08, 80.0),
    "bmi": (10.0, 96.0),
    "HbA1c_level": (3.5, 9.0),
    "blood_glucose_level": (80, 300),
}

# 25.5 % of records carry exactly this BMI: a constant the dataset's authors used for missing values.
IMPUTED_BMI = 27.32

# The lab columns of the Kaggle CSV take only these discrete values, so Stage 2 never saw anything else.
# Kept here because the API image does not ship the CSV; tests/test_pipeline.py checks them against the data.
LAB_VALUES = {
    "HbA1c_level": (3.5, 4.0, 4.5, 4.8, 5.0, 5.7, 5.8, 6.0, 6.1, 6.2, 6.5, 6.6, 6.8, 7.0, 7.5, 8.2, 8.8, 9.0),
    "blood_glucose_level": (80, 85, 90, 100, 126, 130, 140, 145, 155, 158, 159, 160, 200, 220, 240, 260, 280, 300),
}
# Lab values that occur with only one label in the dataset (label-structure leakage; see diasense/leakage.py).
SINGLE_LABEL_LAB_VALUES = {
    "HbA1c_level": {"diabetic_only": (6.8, 7.0, 7.5, 8.2, 8.8, 9.0),
                    "non_diabetic_only": (3.5, 4.0, 4.5, 4.8, 5.0)},
    "blood_glucose_level": {"diabetic_only": (220, 240, 260, 280, 300),
                            "non_diabetic_only": (80, 85, 90, 100, 158)},
}
