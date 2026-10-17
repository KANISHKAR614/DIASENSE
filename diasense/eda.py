"""Exploratory data analysis: figures + a JSON summary, all computed from the training split only
(scripts/train.py passes the training features plus target), so no test-set information informs
modelling choices."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import config as C
from .evaluation import wilson_interval
from .leakage import value_sets

PAL = {0: "#2a78d6", 1: "#e0592a"}


def _save(fig, name, rect=(0, 0, 1, 1)):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(C.FIGURES / name, dpi=150)
    plt.close(fig)


def run(train: pd.DataFrame, write_summary: bool = True) -> dict:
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

    numeric_distributions_figure(train)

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

    glycemic_rate_figure(train)
    group_rate_figure(train_b)

    num = train[["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level", C.TARGET]]
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7, 6.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="Pearson r")
    ax.set_title("Pearson correlation, numeric and 0/1 columns (training split)", fontsize=10)
    fig.text(0.01, 0.01, "r with the 0/1 label is the point-biserial correlation. Gender and smoking are categorical (not shown).\n"
             "The lab-value correlations come mostly from values seen with only one label (target leakage).", fontsize=6.5)
    _save(fig, "eda_correlation_heatmap.png", rect=(0, 0.07, 1, 1))
    out["correlation_with_target"] = corr[C.TARGET].drop(C.TARGET).round(4).to_dict()

    glycemic_boundary_figure(train)

    if write_summary:
        (C.REPORTS / "eda_summary.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def _rate_ci(g):
    """Positive rate, 95% Wilson interval half-widths and n for each group of a groupby on the target."""
    k, n = g.sum(), g.count()
    lo_hi = np.array([wilson_interval(int(a), int(b)) for a, b in zip(k, n)])
    rate = (k / n).to_numpy()
    return rate, np.clip(np.vstack([rate - lo_hi[:, 0], lo_hi[:, 1] - rate]), 0, None), n.to_numpy()


def _bars_with_ci(ax, labels, rate, err, n, colors, overall):
    ax.bar(labels, rate, color=colors, yerr=err, capsize=2, error_kw={"lw": 0.8})
    ax.axhline(overall, ls="--", c="0.4", lw=0.8)
    for i, (r, e, m) in enumerate(zip(rate, err[1], n)):
        ax.text(i, r + e + 0.025 * max(rate + err[1]), f"n={m:,}", ha="center", va="bottom", fontsize=5.5, rotation=90)


def numeric_distributions_figure(train: pd.DataFrame):
    """Within-class distributions. Age/BMI are continuous (density histograms); the lab columns take only
    18 discrete values each, so they are shown as the share of each class's records at each value."""
    y = train[C.TARGET]
    lab = {0: "non-diabetic (0)", 1: "diabetic (1)"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (col, unit) in zip(axes[0], [("age", "years"), ("bmi", "kg/m²")]):
        for cls in (0, 1):
            ax.hist(train.loc[y == cls, col], bins=40, density=True, alpha=0.55, color=PAL[cls], label=lab[cls])
        ax.set(xlabel=f"{col} ({unit})", ylabel="Density within class")
        ax.legend(fontsize=7)
    axes[0, 0].set_title("Age (top-coded at 80 in the dataset)", fontsize=10)
    share = (train.bmi == C.IMPUTED_BMI).mean()
    axes[0, 1].set_title(f"BMI (spike: {C.IMPUTED_BMI} = imputed constant, {share:.1%} of training rows)", fontsize=10)
    for ax, (col, name) in zip(axes[1], [("HbA1c_level", "HbA1c (%)"), ("blood_glucose_level", "Blood glucose (mg/dL)")]):
        vals = sorted(train[col].unique())
        x = np.arange(len(vals))
        for k, cls in enumerate((0, 1)):
            sh = train.loc[y == cls, col].value_counts(normalize=True).reindex(vals, fill_value=0)
            ax.bar(x + (k - 0.5) * 0.4, sh.values, width=0.4, color=PAL[cls], label=lab[cls])
        ax.set_xticks(x, [f"{v:g}" for v in vals], rotation=90, fontsize=7)
        ax.set(xlabel=f"{name} — only these 18 values occur", ylabel="Share of class records")
        ax.set_title(f"{name.split(' (')[0]} (discrete values)", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("Feature distributions by label (training split)", fontsize=11)
    _save(fig, "eda_numeric_distributions.png")


def glycemic_rate_figure(train: pd.DataFrame):
    """Diabetes rate at each lab value, coloured by whether the value occurs with one label or both."""
    y = train[C.TARGET]
    sets = value_sets(train, y)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (col, name) in zip(axes, [("HbA1c_level", "HbA1c (%)"), ("blood_glucose_level", "Blood glucose (mg/dL)")]):
        rate, err, n = _rate_ci(train.groupby(col)[C.TARGET])
        vals = sorted(train[col].unique())
        colors = [PAL[1] if v in sets[col]["diabetic_only"] else PAL[0] if v in sets[col]["non_diabetic_only"] else "0.6"
                  for v in vals]
        _bars_with_ci(ax, [f"{v:g}" for v in vals], rate, err, n, colors, y.mean())
        for i, v in enumerate(vals):
            if v in sets[col]["non_diabetic_only"]:
                ax.plot(i, 0.012, marker="v", color=PAL[0], ms=4)
        ax.set(xlabel=name, ylabel="Share labelled diabetic", ylim=(0, 1.12))
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        ax.set_title(f"Diabetes rate by {name.split(' (')[0]} value (training split)", fontsize=10)
    axes[0].legend(handles=[Patch(color=PAL[1], label="value only on diabetic records"),
                            Patch(color=PAL[0], label="value only on non-diabetic records (rate 0, ▼)"),
                            Patch(color="0.6", label="shared value (both labels)"),
                            Line2D([], [], ls="--", c="0.4", label="overall rate"),
                            Line2D([], [], ls="", marker="|", c="k", label="95% Wilson CI")],
                   fontsize=6.5, loc="center left")
    _save(fig, "eda_glycemic_positive_rate.png")


def group_rate_figure(train_b: pd.DataFrame):
    """Diabetes rate (95% Wilson CI) for every categorical input and for age / BMI bands."""
    overall = train_b[C.TARGET].mean()
    panels = [("gender", "Gender"), ("smoking_history", "Smoking history"), ("hypertension", "Hypertension (0/1)"),
              ("heart_disease", "Heart disease (0/1)"), ("age_band", "Age band (years)"), ("bmi_band", "BMI band (kg/m²)")]
    nice = lambda iv: f"{iv.left:g}–{min(iv.right, 80 if iv.right == 81 else iv.right):g}" if hasattr(iv, "left") else str(iv)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for ax, (col, name) in zip(axes.ravel(), panels):
        g = train_b.groupby(col, observed=True)[C.TARGET]
        rate, err, n = _rate_ci(g)
        labels = [nice(k) for k in g.mean().index]
        _bars_with_ci(ax, labels, rate, err, n, PAL[0], overall)
        ax.set(xlabel=name, ylabel="Share labelled diabetic", ylim=(0, max(rate + err[1]) * 1.35))
        ax.tick_params(axis="x", rotation=30, labelsize=7)
    fig.suptitle("Diabetes rate by group, with 95% Wilson CI and n (training split; dashed = overall rate)", fontsize=11)
    _save(fig, "eda_categorical_positive_rate.png")


def chart_data(train: pd.DataFrame) -> dict:
    """The numbers behind the EDA figures (training split only), for the dashboard's interactive charts.

    Same groupings, Wilson intervals and histogram bins as the PNG figures; nothing depends on a patient's inputs.
    """
    y = train[C.TARGET]
    sets = value_sets(train, y)
    train_b = train.assign(bmi_band=pd.cut(train.bmi, [0, 18.5, 25, 30, 35, 100]),
                           age_band=pd.cut(train.age, [0, 18, 30, 45, 60, 81]))
    nice = lambda iv: f"{iv.left:g}–{min(iv.right, 80 if iv.right == 81 else iv.right):g}" if hasattr(iv, "left") else (
        f"{iv:g}" if isinstance(iv, float) else str(iv))

    def rates(col):
        g = train_b.groupby(col, observed=True)[C.TARGET]
        out = []
        for key, k, n in zip(g.sum().index, g.sum(), g.count()):
            row = {"label": nice(key), "records": int(n), "positives": int(k), "rate": float(k / n),
                   "ci95": list(wilson_interval(int(k), int(n)))}
            if col in sets:
                row["region"] = ("diabetic_only" if key in sets[col]["diabetic_only"] else
                                 "non_diabetic_only" if key in sets[col]["non_diabetic_only"] else "shared")
            out.append(row)
        return out

    def distribution(col):
        if col in ("age", "bmi"):          # same 40 bins as the PNG histograms, edges over both classes
            edges = np.histogram_bin_edges(train[col], bins=40)
            counts = {c: np.histogram(train.loc[y == c, col], bins=edges)[0] for c in (0, 1)}
            labels = [f"{a:.1f}–{b:.1f}" for a, b in zip(edges[:-1], edges[1:])]
        else:
            vals = sorted(train[col].unique())
            counts = {c: train.loc[y == c, col].value_counts().reindex(vals, fill_value=0).to_numpy() for c in (0, 1)}
            labels = [f"{v:g}" for v in vals]
        return {"labels": labels, "class_records": {str(c): int((y == c).sum()) for c in (0, 1)},
                "counts": {str(c): counts[c].astype(int).tolist() for c in (0, 1)}}

    groups = ["gender", "smoking_history", "hypertension", "heart_disease", "age_band", "bmi_band",
              "HbA1c_level", "blood_glucose_level"]
    return {"split": "train", "records": int(len(train)), "positives": int(y.sum()), "overall_rate": float(y.mean()),
            "rates": {g: rates(g) for g in groups},
            "distributions": {c: distribution(c) for c in ("age", "bmi", "HbA1c_level", "blood_glucose_level")}}


def _cell_edges(observed, lo, hi):
    """Cell edges around each observed value: midpoints between neighbours, axis limits at the ends."""
    return [lo] + [(a + b) / 2 for a, b in zip(observed, observed[1:])] + [hi]


def glycemic_boundary_figure(train: pd.DataFrame):
    """HbA1c vs glucose by label, shading the lab values that occur with only one label in `train`.

    These single-label regions are the dataset's real label boundary; the ADA cut-offs are drawn
    only for reference, because many non-diabetic records sit exactly on them (HbA1c 6.5/6.6, glucose 200).
    """
    y = train[C.TARGET]
    sets = value_sets(train, y)
    xlim, ylim = (3.2, 9.3), (70, 310)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    hs, gs = sorted(train.HbA1c_level.unique()), sorted(train.blood_glucose_level.unique())
    he, ge = _cell_edges(hs, *xlim), _cell_edges(gs, *ylim)
    for i, h in enumerate(hs):
        for j, g in enumerate(gs):
            pos = h in sets["HbA1c_level"]["diabetic_only"] or g in sets["blood_glucose_level"]["diabetic_only"]
            neg = h in sets["HbA1c_level"]["non_diabetic_only"] or g in sets["blood_glucose_level"]["non_diabetic_only"]
            if pos != neg:   # both would be a contradictory combination, which never occurs: leave unshaded
                ax.fill_between([he[i], he[i + 1]], ge[j], ge[j + 1], color=PAL[1 if pos else 0], alpha=0.14, lw=0)
    sample = train.sample(min(6000, len(train)), random_state=C.SEED)
    rng = np.random.default_rng(0)
    for cls in (0, 1):
        s = sample[sample[C.TARGET] == cls]
        ax.scatter(s.HbA1c_level + rng.normal(0, 0.04, len(s)), s.blood_glucose_level + rng.normal(0, 0.4, len(s)),
                   s=4, alpha=0.35, color=PAL[cls])
    ax.axvline(6.5, ls=":", c="0.35", lw=0.9)
    ax.axhline(200, ls=":", c="0.35", lw=0.9)
    ax.set(xlim=xlim, ylim=ylim, xlabel="HbA1c (%)", ylabel="Blood glucose (mg/dL)",
           title="Glycemic values by label (training split, 6,000-record sample)")
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", color=PAL[0], label="diabetes = 0"),
        Line2D([], [], ls="", marker="o", color=PAL[1], label="diabetes = 1"),
        Patch(color=PAL[1], alpha=0.25, label="value only ever seen on diabetic records"),
        Patch(color=PAL[0], alpha=0.25, label="value only ever seen on non-diabetic records"),
        Line2D([], [], ls=":", c="0.35", label="ADA cut-offs 6.5 % / 200 mg/dL (reference)"),
    ], fontsize=7, loc="upper left", framealpha=0.9)
    _save(fig, "eda_glycemic_boundary.png")
