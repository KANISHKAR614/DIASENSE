"""Evaluation metrics, calibration and paired Stage 1 vs Stage 2 comparison."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def expected_calibration_error(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def best_f1_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "ece": expected_calibration_error(y, p),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def curves(y, p, points: int = 60) -> dict:
    """Down-sampled ROC / PR / calibration curves for the dashboard."""
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    pick = lambda n: np.unique(np.linspace(0, n - 1, min(points, n)).astype(int))
    i, j = pick(len(fpr)), pick(len(prec))
    frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    r = lambda a: [round(float(v), 4) for v in a]
    return {
        "roc": {"fpr": r(fpr[i]), "tpr": r(tpr[i])},
        "pr": {"recall": r(rec[j]), "precision": r(prec[j])},
        "calibration": {"mean_predicted": r(mean_pred), "fraction_positive": r(frac_pos)},
    }


def mcnemar(y, pred_a, pred_b) -> dict:
    """McNemar test with continuity correction on paired predictions (same records)."""
    ca, cb = pred_a == y, pred_b == y
    b = int((ca & ~cb).sum())  # A right, B wrong
    c = int((~ca & cb).sum())  # A wrong, B right
    stat = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) else 0.0
    return {"a_correct_b_wrong": b, "a_wrong_b_correct": c, "chi2": float(stat),
            "p_value": float(chi2.sf(stat, 1))}


def paired_bootstrap(y, pa, pb, n: int = 1000, seed: int = 42) -> dict:
    """95% CI for the Stage2 - Stage1 difference in ROC-AUC and PR-AUC on the same test records."""
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    d_roc, d_pr = [], []
    for _ in range(n):
        k = rng.integers(0, len(y), len(y))
        if y[k].min() == y[k].max():
            continue
        d_roc.append(roc_auc_score(y[k], pb[k]) - roc_auc_score(y[k], pa[k]))
        d_pr.append(average_precision_score(y[k], pb[k]) - average_precision_score(y[k], pa[k]))
    ci = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return {"resamples": len(d_roc), "roc_auc_diff_ci95": ci(d_roc), "pr_auc_diff_ci95": ci(d_pr)}
