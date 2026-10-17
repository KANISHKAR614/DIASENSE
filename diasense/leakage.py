"""Label-structure leakage: lab values that occur with only one label.

In the Kaggle dataset each HbA1c / glucose value is either *shared* (seen with both labels) or
*single-label*: HbA1c >= 6.8 and glucose >= 220 only ever appear on diabetic records, while
HbA1c <= 5.0 and glucose 80/85/90/100/158 only ever appear on non-diabetic records. A record holding a
single-label value is labelled by that value alone, so any model that sees the lab values scores it
perfectly. Inside the shared range the diabetes rate is roughly flat across lab values.

Note that "every record above the highest non-diabetic value is diabetic" is true of any dataset by
construction; the evidence is how many records fall in the single-label regions, on both sides.
Everything here is computed from data; nothing is hard-coded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from .evaluation import metrics, paired_bootstrap

LABS = C.STAGE2_EXTRA
REGIONS = ("diabetic_only", "non_diabetic_only", "shared")


def value_sets(X: pd.DataFrame, y: pd.Series) -> dict:
    """Per lab feature: sorted values seen only with diabetes=1, only with diabetes=0, and with both."""
    out = {}
    for f in LABS:
        pos, neg = set(X.loc[y == 1, f]), set(X.loc[y == 0, f])
        out[f] = {"diabetic_only": sorted(pos - neg), "non_diabetic_only": sorted(neg - pos),
                  "shared": sorted(pos & neg)}
    return out


def regions(X: pd.DataFrame, sets: dict) -> pd.Series:
    """'diabetic_only' / 'non_diabetic_only' if any lab value is single-label, else 'shared'.

    A record with one value from each single-label side would be 'conflict' (none exist in this dataset).
    Values absent from `sets` entirely count as shared.
    """
    pos = np.zeros(len(X), bool)
    neg = np.zeros(len(X), bool)
    for f in LABS:
        pos |= X[f].isin(sets[f]["diabetic_only"]).to_numpy()
        neg |= X[f].isin(sets[f]["non_diabetic_only"]).to_numpy()
    r = np.select([pos & neg, pos, neg], ["conflict", "diabetic_only", "non_diabetic_only"], "shared")
    return pd.Series(r, index=X.index, name="region")


def region_counts(X: pd.DataFrame, y: pd.Series, sets: dict) -> dict:
    r = regions(X, sets)
    out = {"records": int(len(X)), "positives": int(y.sum())}
    for name in REGIONS + ("conflict",):
        m = (r == name).to_numpy()
        out[name] = {"records": int(m.sum()), "positives": int(y.to_numpy()[m].sum())}
    return out


def shared_range_rates(X: pd.DataFrame, y: pd.Series, sets: dict) -> dict:
    """P(diabetes | lab value) restricted to shared-range records: flat rates mean no dose-response."""
    m = (regions(X, sets) == "shared").to_numpy()
    d = X[m].assign(_y=y.to_numpy()[m])
    return {f: {str(k): round(float(v), 4) for k, v in d.groupby(f)["_y"].mean().items()} for f in LABS}


def conditional_independence(df: pd.DataFrame) -> dict:
    """Within each class, chi-square tests of each lab value against every Stage-1 feature and the other lab.

    If no test is significant, the lab values carry no information about a record beyond its label,
    i.e. they look sampled per class, which is why they cannot refine Stage 1 inside the shared range.
    """
    tests = []
    for cls in (0, 1):
        d = df[df[C.TARGET] == cls]
        pairs = [(lab, f) for lab in LABS for f in C.STAGE1_FEATURES] + [tuple(LABS)]
        for lab, f in pairs:
            other = pd.qcut(d[f], 5, duplicates="drop") if d[f].nunique() > 10 else d[f]
            tests.append({"class": cls, "lab": lab, "feature": f,
                          "p_value": round(float(chi2_contingency(pd.crosstab(d[lab], other))[1]), 4)})
    alpha = 0.05 / len(tests)
    return {"tests": tests, "n_tests": len(tests), "bonferroni_alpha": round(alpha, 5),
            "significant_after_bonferroni": sum(t["p_value"] < alpha for t in tests),
            "significant_at_0.05_uncorrected": sum(t["p_value"] < 0.05 for t in tests)}


def likelihood_ratios(X: pd.DataFrame, y: pd.Series, sets: dict) -> dict:
    """P(value | diabetic) / P(value | non-diabetic) for each shared lab value (fit on the given data)."""
    out = {}
    for f in LABS:
        pos = X.loc[y == 1, f].value_counts(normalize=True)
        neg = X.loc[y == 0, f].value_counts(normalize=True)
        out[f] = {str(v): round(float(pos[v] / neg[v]), 4) for v in sets[f]["shared"]}
    return out


def bayes_update(p1, X: pd.DataFrame, lrs: dict) -> np.ndarray:
    """Stage-1 odds times the lab likelihood ratios: the best use of shared lab values if they are
    conditionally independent of the Stage-1 features given the label (values without a ratio count as 1)."""
    odds = np.asarray(p1) / (1 - np.asarray(p1))
    for f in LABS:
        odds = odds * X[f].astype(str).map(lrs[f]).fillna(1.0).to_numpy()
    return odds / (1 + odds)


def stage1_subsets(X_tr: pd.DataFrame, X_te: pd.DataFrame, y_te, p1) -> dict:
    """Stage 1 on test subsets that could inflate or distort it: records whose six Stage-1 inputs also occur
    in the training split ("twins"), and records carrying the dataset's constant imputed BMI."""
    y, p1 = np.asarray(y_te), np.asarray(p1)
    key = lambda X: X[C.STAGE1_FEATURES].astype(str).agg("|".join, axis=1)
    twin = key(X_te).isin(set(key(X_tr))).to_numpy()
    imputed = (X_te.bmi == C.IMPUTED_BMI).to_numpy()
    out = {}
    for name, m in (("stage1_inputs_also_in_train", twin), ("stage1_inputs_not_in_train", ~twin),
                    (f"bmi_{C.IMPUTED_BMI}_imputed", imputed), ("bmi_recorded", ~imputed)):
        out[name] = {"records": int(m.sum()), "positives": int(y[m].sum()),
                     "roc_auc": round(float(roc_auc_score(y[m], p1[m])), 4),
                     "pr_auc": round(float(average_precision_score(y[m], p1[m])), 4)}
    return out


def _m(y, p, thr):
    out = metrics(y, p, thr)
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
    out["records"], out["positives"] = int(len(y)), int(np.sum(y))
    return out


def evaluate(X_te, y_te, p1, p2, t1: float, t2: float, sets: dict, lrs: dict | None = None) -> dict:
    """Compare Stage 1, Stage 2, the data-derived rule and a rule + Stage 1 hybrid on the held-out set.

    `sets` (and `lrs`, if given) must come from the training split only. Thresholds are the deployed
    (CV-derived) ones; nothing here is tuned on the test set. The rule and hybrid are diagnostics of the
    dataset's labelling, not clinical baselines.
    """
    y = np.asarray(y_te)
    p1, p2 = np.asarray(p1), np.asarray(p2)
    r = regions(X_te, sets).to_numpy()
    pos, neg, shared = r == "diabetic_only", r == "non_diabetic_only", r == "shared"
    rule = pos.astype(float)                                   # positive iff a diabetic-only value is present
    hybrid = np.where(pos, 1.0, np.where(neg, 0.0, p1))        # single-label values decide, else Stage 1
    ada = ((X_te.HbA1c_level >= 6.5) | (X_te.blood_glucose_level >= 200)).astype(float).to_numpy()
    res = {
        "all_test": {
            "Stage 1 model (primary)": _m(y, p1, t1),
            "Stage 2 model (exploratory)": _m(y, p2, t2),
            "Data-derived rule (diabetic-only lab value present)": _m(y, rule, 0.5),
            "Rule + Stage 1 hybrid": _m(y, hybrid, t1),
            "ADA cut-off rule (HbA1c >= 6.5 or glucose >= 200)": _m(y, ada, 0.5),
        },
        "shared_range": {
            "Stage 1 model (primary)": _m(y[shared], p1[shared], t1),
            "Stage 2 model (exploratory)": _m(y[shared], p2[shared], t2),
        },
        "single_label_regions": {},
        "shared_range_bootstrap_stage2_minus_stage1": paired_bootstrap(y[shared], p1[shared], p2[shared]),
        "rule_reconstructs_labels": {
            "diabetic_only_records_all_diabetic": bool((y[pos] == 1).all()),
            "non_diabetic_only_records_all_non_diabetic": bool((y[neg] == 0).all()),
            "exceptions": int((y[pos] == 0).sum() + (y[neg] == 1).sum()),
        },
        "thresholds": {"stage1": t1, "stage2": t2, "hybrid": t1, "rules": 0.5},
    }
    if lrs is not None:
        pb = bayes_update(p1, X_te, lrs)
        res["shared_range"]["Stage 1 x lab likelihood ratios (Bayes update)"] = _m(y[shared], pb[shared], t1)
    for name, m in (("diabetic_only", pos), ("non_diabetic_only", neg)):
        res["single_label_regions"][name] = {
            "records": int(m.sum()), "positives": int(y[m].sum()),
            "stage1_flagged": int((p1[m] >= t1).sum()), "stage2_flagged": int((p2[m] >= t2).sum()),
            "stage1_accuracy": round(float(((p1[m] >= t1) == y[m]).mean()), 4) if m.any() else None,
            "stage2_accuracy": round(float(((p2[m] >= t2) == y[m]).mean()), 4) if m.any() else None,
        }
    return res
