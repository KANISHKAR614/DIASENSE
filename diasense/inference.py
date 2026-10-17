"""Loads trained artifacts and serves predictions / explanations / what-if scenarios."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .explain import shapley_values, sweep, what_if

# Display bands only (not clinical categories).
BANDS = [(0.10, "Low"), (0.30, "Moderate"), (0.60, "Elevated"), (1.01, "High")]
LAB_NAMES = {"HbA1c_level": ("HbA1c", "%"), "blood_glucose_level": ("glucose", "mg/dL")}


def risk_band(p: float) -> str:
    return next(label for cut, label in BANDS if p < cut)


def lab_warnings(record: dict) -> list[dict]:
    """Warnings for lab values the Stage 2 model cannot meaningfully score (see diasense/leakage.py)."""
    out = []
    for f, (name, unit) in LAB_NAMES.items():
        v = record.get(f)
        if v is None:
            continue
        seen = C.LAB_VALUES[f]
        single = C.SINGLE_LABEL_LAB_VALUES[f]
        if not any(np.isclose(v, s) for s in seen):
            out.append({"type": "out_of_training_distribution", "feature": f, "message":
                        f"{name[0].upper()}{name[1:]} {v:g} {unit} never occurs in the training data, which contains only {len(seen)} "
                        f"distinct {name} values ({seen[0]:g}–{seen[-1]:g} {unit}). Stage 2 has never seen this value and "
                        "its estimate can jump sharply between neighbouring values, so treat it as unreliable."})
        elif any(np.isclose(v, s) for s in single["diabetic_only"]):
            out.append({"type": "single_label_value", "feature": f, "side": "diabetic", "message":
                        f"Every training record with {name} {v:g} {unit} is labelled diabetic. This is how the dataset "
                        "was built (target leakage), so Stage 2 simply reproduces that label; a very high estimate "
                        "here is not medical certainty."})
        elif any(np.isclose(v, s) for s in single["non_diabetic_only"]):
            out.append({"type": "single_label_value", "feature": f, "side": "non_diabetic", "message":
                        f"No training record with {name} {v:g} {unit} is labelled diabetic. This is how the dataset "
                        "was built (target leakage), so Stage 2 simply reproduces that label; a very low estimate "
                        "here does not rule diabetes out."})
    if {w.get("side") for w in out} >= {"diabetic", "non_diabetic"}:
        out.append({"type": "contradictory_combination", "feature": None, "message":
                    "This HbA1c / glucose combination never occurs in the dataset: one value is only ever seen on "
                    "diabetic records and the other only on non-diabetic records. Stage 2's estimate for it is arbitrary."})
    return out


class ModelService:
    def __init__(self, artifacts_dir=C.ARTIFACTS):
        self.dir = artifacts_dir
        meta_path = artifacts_dir / "deployment.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} missing - run `python scripts/train.py` first.")
        self.meta = json.loads(meta_path.read_text())
        self.models = {s: joblib.load(artifacts_dir / f"stage{s}_model.joblib") for s in (1, 2)}
        self.background = pd.read_csv(artifacts_dir / "shap_background.csv")

    def _proba(self, stage: int, df: pd.DataFrame) -> np.ndarray:
        return self.models[stage].predict_proba(df[C.STAGE_FEATURES[stage]])[:, 1]

    def predict(self, stage: int, record: dict) -> dict:
        p = float(self._proba(stage, pd.DataFrame([record]))[0])
        info = self.meta["stages"][str(stage)]
        return {
            "stage": stage,
            "model": info["model"],
            "probability": p,
            "risk_band": risk_band(p),
            "threshold": info["threshold"],
            "flagged": p >= info["threshold"],
            # Stage 2 is exploratory: its lab inputs largely determine the dataset's label.
            "exploratory": stage == 2,
            "warnings": lab_warnings(record) if stage == 2 else [],
        }

    def explain(self, stage: int, record: dict) -> dict:
        feats = C.STAGE_FEATURES[stage]
        return shapley_values(lambda df: self._proba(stage, df), record, self.background, feats)

    def what_if(self, stage: int, record: dict, changes: dict) -> dict:
        one = lambda r: float(self._proba(stage, pd.DataFrame([r]))[0])
        return what_if(one, record, changes)

    def sweep(self, stage: int, record: dict, feature: str, values) -> dict:
        f = lambda df: self._proba(stage, df)
        out = sweep(f, record, feature, values)
        if feature in C.LAB_VALUES:
            # The sweep grid is mostly made of values the model never saw; also score the ones it did.
            seen = list(C.LAB_VALUES[feature])
            out["training_values"] = {"values": seen, "probabilities": sweep(f, record, feature, seen)["probabilities"]}
            name = LAB_NAMES[feature][0]
            out["warning"] = (f"{name[0].upper()}{name[1:]} takes only {len(seen)} distinct values in the training data. "
                              "Between them the curve shows how the model handles values it never saw "
                              "(out of training distribution), not a clinical dose-response.")
        return out


@lru_cache(maxsize=1)
def get_service() -> ModelService:
    return ModelService()
