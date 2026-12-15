import numpy as np
import pytest

from lextrust.evaluation import stats as S


def test_holm_known():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert S.holm([0.5]) == [0.5]


def test_paired_bootstrap_detects_effect():
    a = np.r_[np.ones(60), np.zeros(40)]
    b = np.r_[np.ones(10), np.zeros(90)]
    r = S.paired_bootstrap_diff(a, b, n_boot=2000)
    assert r["diff"] == pytest.approx(0.5)
    assert r["ci_low"] > 0.35 and r["p_one_sided"] < 0.01


def test_paired_bootstrap_null():
    a = np.zeros(50)
    r = S.paired_bootstrap_diff(a, a, n_boot=500)
    assert r["diff"] == 0 and r["p_one_sided"] == 1.0


def test_bootstrap_ci_contains_mean():
    v = np.random.default_rng(1).random(300)
    m, lo, hi = S.bootstrap_ci(v, n_boot=1000)
    assert lo < m < hi


def test_kendall():
    assert S.kendall_tau([1, 2, 3], [1, 2, 3]) == 1.0
    assert S.kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0
