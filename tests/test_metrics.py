import numpy as np
import pytest

from lextrust.evaluation import metrics as M


def test_classification_known_values():
    y = [0, 0, 1, 1, 2]
    p = [0, 1, 1, 1, 0]
    r = M.classification_report(y, p, 3)
    assert r["accuracy"] == pytest.approx(0.6)
    # class0: P=1/2 R=1/2 F=.5 ; class1: P=2/3 R=1 F=.8 ; class2: P=0 R=0 F=0
    assert r["per_class"][1]["precision"] == pytest.approx(2 / 3)
    assert r["macro_f1"] == pytest.approx((0.5 + 0.8 + 0.0) / 3)
    assert r["weighted_f1"] == pytest.approx((0.5 * 2 + 0.8 * 2 + 0) / 5)
    assert r["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]


def test_macro_f1_matches_sklearn():
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 5, 200), rng.integers(0, 5, 200)
    assert M.classification_report(y, p, 5)["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert M.classification_report(y, p, 5)["weighted_f1"] == pytest.approx(f1_score(y, p, average="weighted"))


def test_ece_perfect_and_known():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert M.ece(probs, [0, 1]) == pytest.approx(0.0)
    # all conf 0.8, half correct -> ECE = |0.5-0.8| = 0.3
    probs = np.array([[0.8, 0.2]] * 4)
    assert M.ece(probs, [0, 0, 1, 1]) == pytest.approx(0.3)


def test_brier_nll():
    probs = np.array([[0.5, 0.5], [0.9, 0.1]])
    assert M.brier(probs, [0, 0]) == pytest.approx(((0.25 + 0.25) + (0.01 + 0.01)) / 2)
    assert M.nll(probs, [0, 0]) == pytest.approx(-(np.log(0.5) + np.log(0.9)) / 2)


def test_risk_coverage():
    cov, risk, aurc = M.risk_coverage([0.9, 0.8, 0.7, 0.6], [True, False, True, False])
    assert risk.tolist() == pytest.approx([0.0, 0.5, 1 / 3, 0.5])
    assert aurc == pytest.approx((0 + 0.5 + 1 / 3 + 0.5) / 4)
    assert M.selective_accuracy([0.9, 0.8, 0.7, 0.6], [True, False, True, False], 0.25) == pytest.approx(1.0)


def test_robustness_pairs():
    y = np.array([0, 1, 2, 0])
    po = np.array([0, 1, 1, 0])
    pp = np.array([0, 2, 1, 1])
    r = M.robustness_pair_metrics(y, po, pp, np.zeros(4), np.full(4, -0.1), distractor=np.array([1, 2, 0, 1]))
    assert r["original_accuracy"] == 0.75 and r["perturbed_accuracy"] == 0.25
    assert r["flip_rate"] == 0.5
    assert r["conditional_robust_accuracy"] == pytest.approx(1 / 3)
    assert r["flip_to_distractor_rate"] == pytest.approx(0.5)
    assert r["mean_delta_p_gold"] == pytest.approx(-0.1)


def test_cohens_h():
    assert M.cohens_h(0.5, 0.5) == 0
    assert M.cohens_h(0.2, 0.1) > 0


def test_cohens_kappa_known_values():
    from lextrust.annotations.agreement import cohens_kappa

    assert cohens_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"]) == (1.0, None)
    # classic 2x2 example: po = 0.7, pe = 0.5 -> kappa = 0.4
    a = ["yes"] * 5 + ["no"] * 5
    b = ["yes"] * 4 + ["no"] + ["no"] * 3 + ["yes"] * 2
    assert abs(cohens_kappa(a, b)[0] - 0.4) < 1e-9
    # undefined when expected agreement is 1 (scorer 1.x returned 1.0 here)
    assert cohens_kappa(["yes"] * 4, ["yes"] * 4)[0] is None
