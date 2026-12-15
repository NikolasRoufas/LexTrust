"""Case-level bootstrap and multiple-comparison utilities."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def bootstrap_ci(values: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0,
                 stat: Callable[[np.ndarray], float] = np.mean) -> tuple[float, float, float]:
    """Percentile bootstrap CI of ``stat`` over rows of ``values`` (one row per case)."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    n = len(values)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.array([stat(values[i]) for i in idx]) if stat is not np.mean else values[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(stat(values)), float(lo), float(hi)


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean(a - b) over cases with CI and one-sided p-value for the alternative mean(a - b) > 0.

    ``a`` and ``b`` are per-case values (e.g. seed-averaged flip indicators) aligned by case.
    p is the bootstrap probability that the resampled difference is <= 0 (with +1 smoothing).
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p = (1 + (boots <= 0).sum()) / (n_boot + 1)
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "p_one_sided": float(p), "n": int(len(d))}


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall tau-a between two score vectors (no tie correction)."""
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return float(s / (n * (n - 1) / 2)) if n > 1 else float("nan")
