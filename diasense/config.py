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
