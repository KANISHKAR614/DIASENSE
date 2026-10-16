"""Exact interventional Shapley values (SHAP) over the raw user-facing inputs, plus what-if analysis.

With at most 8 inputs we can enumerate all 2^n coalitions, so the values are exact
(equivalent to shap.ExactExplainer with an independent/interventional masker) rather than
sampled approximations. Contributions are in probability units and satisfy
    base_value + sum(contributions) == model probability for the record.
"""
from __future__ import annotations

from itertools import product
from math import factorial

import numpy as np
import pandas as pd


def shapley_values(predict_proba, record: dict, background: pd.DataFrame, features: list[str]) -> dict:
    n = len(features)
    masks = np.array(list(product([0, 1], repeat=n)), dtype=bool)  # 2^n coalitions
    B = len(background)
    big = pd.concat([background[features]] * len(masks), ignore_index=True)
    rows = np.repeat(np.arange(len(masks)), B)
    for j, f in enumerate(features):
        use = masks[rows, j]
        if use.any():
            numeric = pd.api.types.is_numeric_dtype(big[f])
            col = big[f].to_numpy(dtype=float if numeric else object, copy=True)
            col[use] = record[f]
            big[f] = col
    preds = predict_proba(big)
    v = preds.reshape(len(masks), B).mean(axis=1)
    key = {tuple(m): i for i, m in enumerate(masks)}
    w = [factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)]
    phi = np.zeros(n)
    for m in masks:
        s = int(m.sum())
        for i in range(n):
            if not m[i]:
                with_i = m.copy()
                with_i[i] = True
                phi[i] += w[s] * (v[key[tuple(with_i)]] - v[key[tuple(m)]])
    base = float(v[key[tuple([False] * n)]])
    full = float(v[key[tuple([True] * n)]])
    return {
        "base_value": base,
        "prediction": full,
        "contributions": {f: float(p) for f, p in zip(features, phi)},
    }


def what_if(predict_one, record: dict, changes: dict) -> dict:
    new = {**record, **changes}
    before, after = predict_one(record), predict_one(new)
    return {"original_probability": before, "new_probability": after,
            "delta": after - before, "modified_record": new}


def sweep(predict_many, record: dict, feature: str, values) -> dict:
    df = pd.DataFrame([{**record, feature: v} for v in values])
    return {"feature": feature, "values": list(values), "probabilities": predict_many(df).tolist()}
