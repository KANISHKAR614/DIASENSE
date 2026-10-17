"""Report figures that depend on fitted models (used by scripts/train.py and scripts/make_figures.py)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

CMAP = "coolwarm"
CATEGORICAL_COLOR = "#8a8a8a"


def shap_summary_figure(sv: np.ndarray, rows: pd.DataFrame, feats: list[str], title: str, path, seed: int = 42):
    """Beeswarm-style SHAP summary.

    Numeric features (including 0/1 flags) are coloured by the value's percentile within the plotted
    records, with a colour bar. Categorical features have no value order, so they are drawn in grey
    instead of being given a misleading "low" colour.
    """
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(feats) + 1.4))
    order = np.argsort(np.abs(sv).mean(0))
    any_cat = False
    for pos, j in enumerate(order):
        num = pd.to_numeric(rows[feats[j]], errors="coerce")
        jitter = np.full(len(sv), pos) + rng.normal(0, 0.08, len(sv))
        if num.notna().all():
            ax.scatter(sv[:, j], jitter, c=num.rank(pct=True), cmap=CMAP, vmin=0, vmax=1, s=8)
        else:
            any_cat = True
            ax.scatter(sv[:, j], jitter, color=CATEGORICAL_COLOR, s=8)
    ax.set_yticks(range(len(feats)), [feats[j] for j in order])
    ax.axvline(0, c="k", lw=0.6)
    ax.set_xlabel("Shapley contribution to P(diabetes)")
    ax.set_title(title)
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), CMAP), ax=ax, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Feature value (percentile)")
    if any_cat:
        ax.legend(handles=[Line2D([], [], ls="", marker="o", color=CATEGORICAL_COLOR, ms=5,
                                  label="categorical (no value order)")], loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
