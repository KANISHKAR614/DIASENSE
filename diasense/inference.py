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


def risk_band(p: float) -> str:
    return next(label for cut, label in BANDS if p < cut)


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
        }

    def explain(self, stage: int, record: dict) -> dict:
        feats = C.STAGE_FEATURES[stage]
        return shapley_values(lambda df: self._proba(stage, df), record, self.background, feats)

    def what_if(self, stage: int, record: dict, changes: dict) -> dict:
        one = lambda r: float(self._proba(stage, pd.DataFrame([r]))[0])
        return what_if(one, record, changes)

    def sweep(self, stage: int, record: dict, feature: str, values) -> dict:
        return sweep(lambda df: self._proba(stage, df), record, feature, values)


@lru_cache(maxsize=1)
def get_service() -> ModelService:
    return ModelService()
