"""Evaluation metrics. Implemented directly in numpy so that each formula is
explicit and checked against hand-computed fixtures in ``tests/test_metrics.py``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


# ---------------------------------------------------------------- classification
def confusion(y_true: Sequence[int], y_pred: Sequence[int], n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def per_class_prf(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    pred = cm.sum(0).astype(float)
    true = cm.sum(1).astype(float)
    p = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    r = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)
    return p, r, f, true


def classification_report(y_true, y_pred, n: int) -> dict:
    """Accuracy, micro/macro/weighted F1 (macro over classes present in y_true OR y_pred, as sklearn)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion(y_true, y_pred, n)
    p, r, f, support = per_class_prf(cm)
    present = (cm.sum(0) + cm.sum(1)) > 0
    acc = float((y_true == y_pred).mean()) if len(y_true) else float("nan")
    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "micro_f1": acc,  # single-label: micro-F1 == accuracy
        "macro_f1": float(f[present].mean()) if present.any() else float("nan"),
        "weighted_f1": float((f * support).sum() / support.sum()) if support.sum() else float("nan"),
        "per_class": {
            int(k): {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "support": int(support[k])}
            for k in range(n)
        },
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------- calibration
def ece(probs: np.ndarray, y: Sequence[int], n_bins: int = 15) -> float:
    """Expected calibration error of the max-probability (top-label) confidence, equal-width bins."""
    probs, y = np.asarray(probs), np.asarray(y)
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(probs: np.ndarray, y: Sequence[int]) -> float:
    """Multi-class Brier score: mean over items of sum_k (p_k - 1[y=k])^2."""
    probs = np.asarray(probs)
    onehot = np.eye(probs.shape[1])[np.asarray(y)]
    return float(((probs - onehot) ** 2).sum(1).mean())


def nll(probs: np.ndarray, y: Sequence[int], eps: float = 1e-12) -> float:
    probs = np.asarray(probs)
    return float(-np.log(np.clip(probs[np.arange(len(probs)), np.asarray(y)], eps, 1.0)).mean())


def risk_coverage(conf: Sequence[float], correct: Sequence[bool]) -> tuple[np.ndarray, np.ndarray, float]:
    """Risk-coverage curve when abstaining on the least confident items; returns (coverage, risk, AURC).

    Ties in confidence are broken by original order (stable sort), so the curve is deterministic.
    AURC is the mean selective risk over coverage levels 1/n, 2/n, ..., 1.
    """
    conf = np.asarray(conf, float)
    err = 1.0 - np.asarray(correct, float)
    order = np.argsort(-conf, kind="stable")
    cum_err = np.cumsum(err[order])
    k = np.arange(1, len(conf) + 1)
    risk = cum_err / k
    cov = k / len(conf)
    return cov, risk, float(risk.mean())


def selective_accuracy(conf, correct, coverage: float) -> float:
    cov, risk, _ = risk_coverage(conf, correct)
    i = max(0, int(np.ceil(coverage * len(cov))) - 1)
    return float(1.0 - risk[i])


# ---------------------------------------------------------------- robustness
def robustness_pair_metrics(y: np.ndarray, pred_orig: np.ndarray, pred_pert: np.ndarray,
                            p_gold_orig: np.ndarray, p_gold_pert: np.ndarray,
                            distractor: np.ndarray | None = None) -> dict:
    """Metrics over aligned (original, perturbed) predictions for label-preserving items."""
    y, po, pp = map(np.asarray, (y, pred_orig, pred_pert))
    orig_acc = float((po == y).mean())
    pert_acc = float((pp == y).mean())
    flip = po != pp
    oc = po == y
    out = {
        "n": int(len(y)),
        "original_accuracy": orig_acc,
        "perturbed_accuracy": pert_acc,
        "degradation": orig_acc - pert_acc,
        "flip_rate": float(flip.mean()),
        "conditional_robust_accuracy": float((pp[oc] == y[oc]).mean()) if oc.any() else float("nan"),
        "mean_delta_p_gold": float(np.mean(np.asarray(p_gold_pert) - np.asarray(p_gold_orig))),
    }
    if distractor is not None:
        d = np.asarray(distractor)
        ok = d >= 0
        out["flip_to_distractor_rate"] = float(((pp == d) & (po != d) & ok).sum() / max(1, ok.sum()))
    return out


def cohens_h(p1: float, p2: float) -> float:
    return float(2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2)))
