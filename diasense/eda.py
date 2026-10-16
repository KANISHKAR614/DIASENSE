"""Exploratory data analysis: figures + a JSON summary, computed from the training split only
for anything that could inform modelling choices (the full cleaned data is used only for the
target-distribution overview)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

PAL = {0: "#2a78d6", 1: "#e0592a"}


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIGURES / name, dpi=150)
    plt.close(fig)


def run(train: pd.DataFrame) -> dict:
    """`train` = training split features + target column."""
    y = train[C.TARGET]
    out = {}

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    counts = y.value_counts().sort_index()
    ax.bar(["Non-diabetic (0)", "Diabetic (1)"], counts.values, color=[PAL[0], PAL[1]])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=8)
    ax.set_title("Target distribution (training split)")
    ax.set_ylim(0, counts.max() * 1.2)
    _save(fig, "eda_target_distribution.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    for ax, col in zip(axes.ravel(), ["age", "bmi", "HbA1c_level", "blood_glucose_level"]):
        for cls in (0, 1):
            ax.hist(train.loc[y == cls, col], bins=40, density=True, alpha=0.55, color=PAL[cls],
                    label=f"diabetes={cls}")
        ax.set_title(col)
        ax.legend(fontsize=7)
    _save(fig, "eda_numeric_distributions.png")

    rates = {}
    for col in ["gender", "smoking_history", "hypertension", "heart_disease"]:
        rates[col] = train.groupby(col)[C.TARGET].agg(["mean", "count"]).round(4).to_dict("index")
    train_b = train.assign(bmi_band=pd.cut(train.bmi, [0, 18.5, 25, 30, 35, 100]),
                           age_band=pd.cut(train.age, [0, 18, 30, 45, 60, 81]))
    rates["bmi_band"] = {str(k): v for k, v in
                         train_b.groupby("bmi_band", observed=True)[C.TARGET].mean().round(4).items()}
    rates["age_band"] = {str(k): v for k, v in
                         train_b.groupby("age_band", observed=True)[C.TARGET].mean().round(4).items()}
    out["positive_rate_by_group"] = rates

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, col in zip(axes, ["HbA1c_level", "blood_glucose_level"]):
        r = train.groupby(col)[C.TARGET].mean()
        ax.bar(r.index.astype(str), r.values, color=PAL[1])
        ax.set_title(f"P(diabetes) by {col}")
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        ax.set_ylim(0, 1.05)
    _save(fig, "eda_glycemic_positive_rate.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, col in zip(axes, ["smoking_history", "age_band"]):
        src = train_b if col == "age_band" else train
        r = src.groupby(col, observed=True)[C.TARGET].mean()
        ax.bar(r.index.astype(str), r.values, color=PAL[0])
        ax.set_title(f"P(diabetes) by {col}")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
    _save(fig, "eda_categorical_positive_rate.png")

    num = train[["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level", C.TARGET]]
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Pearson correlation (training split)")
    _save(fig, "eda_correlation_heatmap.png")
    out["correlation_with_target"] = corr[C.TARGET].drop(C.TARGET).round(4).to_dict()

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sample = train.sample(min(6000, len(train)), random_state=C.SEED)
    jitter = np.random.default_rng(0).normal(0, 0.04, len(sample))
    for cls in (0, 1):
        s = sample[sample[C.TARGET] == cls]
        ax.scatter(s.HbA1c_level + jitter[: len(s)], s.blood_glucose_level, s=4, alpha=0.35,
                   color=PAL[cls], label=f"diabetes={cls}")
    ax.axvline(6.5, ls="--", c="k", lw=0.8)
    ax.axhline(200, ls="--", c="k", lw=0.8)
    ax.set_xlabel("HbA1c (%)")
    ax.set_ylabel("Blood glucose (mg/dL)")
    ax.set_title("Glycemic boundary (6,000-record sample)")
    ax.legend(fontsize=7)
    _save(fig, "eda_glycemic_boundary.png")

    (C.REPORTS / "eda_summary.json").write_text(json.dumps(out, indent=2, default=str))
    return out
