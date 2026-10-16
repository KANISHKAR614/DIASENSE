"""Leakage-safe preprocessing and clinically motivated feature engineering.

FeatureEngineer is *stateless*: every derived feature uses fixed published cut-offs
(WHO BMI classes, ADA HbA1c / glucose thresholds), never statistics learned from data,
so it cannot leak test-set information. Scaling/encoding are fitted inside sklearn
Pipelines, i.e. only on training folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def bmi_category(bmi: pd.Series) -> pd.Series:
    """WHO adult BMI classes."""
    return pd.cut(bmi, [-np.inf, 18.5, 25, 30, np.inf], right=False,
                  labels=["underweight", "normal", "overweight", "obese"]).astype(str)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, stage: int = 1, engineered: bool = True):
        self.stage = stage
        self.engineered = engineered

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X)[C.STAGE_FEATURES[self.stage]].copy()
        for c in C.CATEGORICAL:
            X[c] = X[c].astype(object)
        if not self.engineered:
            return X
        X["bmi_category"] = bmi_category(X["bmi"]).astype(object)
        X["age_x_bmi"] = X["age"] * X["bmi"] / 100.0
        X["comorbidity_count"] = X["hypertension"] + X["heart_disease"]
        X["is_adult"] = (X["age"] >= 18).astype(int)
        if self.stage == 2:
            X["hba1c_diabetic_range"] = (X["HbA1c_level"] >= 6.5).astype(int)
            X["hba1c_prediabetic_range"] = X["HbA1c_level"].between(5.7, 6.4).astype(int)
            X["glucose_ge_200"] = (X["blood_glucose_level"] >= 200).astype(int)
        return X


def build_pipeline(stage: int, estimator, engineered: bool = True) -> Pipeline:
    prep = ColumnTransformer([
        ("num", StandardScaler(), make_column_selector(dtype_include="number")),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         make_column_selector(dtype_exclude="number")),
    ])
    return Pipeline([
        ("features", FeatureEngineer(stage=stage, engineered=engineered)),
        ("prep", prep),
        ("model", estimator),
    ])
