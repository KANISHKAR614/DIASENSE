"""Unit tests for the statistics added for uncertainty and feature-experiment reporting."""
import numpy as np
import pytest
from scipy import stats

from diasense.evaluation import bootstrap_metric_ci, corrected_paired_ttest, wilson_interval


def test_wilson_interval_known_value_and_edges():
    lo, hi = wilson_interval(10, 100)                 # textbook value: 0.0552 - 0.1744
    assert lo == pytest.approx(0.0552, abs=1e-4) and hi == pytest.approx(0.1744, abs=1e-4)
    assert wilson_interval(0, 50)[0] == 0.0 and 0 < wilson_interval(0, 50)[1] < 0.08
    assert wilson_interval(50, 50)[1] == pytest.approx(1.0)


def test_corrected_t_test_is_more_conservative_than_plain_paired_t():
    d = [0.004, 0.005, 0.003, 0.006, 0.004]
    plain = stats.ttest_1samp(d, 0).pvalue
    corr = corrected_paired_ttest(d, n_train=800, n_test=200)
    assert corr["p_value"] > plain and corr["folds_improved"] == 5
    assert corr["mean_diff"] == pytest.approx(np.mean(d))
    # with the correction factor set to the plain 1/k it reduces to the ordinary one-sample t-test
    assert corrected_paired_ttest(d, n_train=10**12, n_test=1)["p_value"] == pytest.approx(plain, rel=1e-6)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.6 + rng.random(400) * 0.4, 0, 1)
    ci = bootstrap_metric_ci(y, p, 0.5, n=200, seed=1)
    assert ci["resamples"] == 200
    for k, v in ci.items():
        if k != "resamples":
            assert v["ci95"][0] <= v["estimate"] <= v["ci95"][1], k
