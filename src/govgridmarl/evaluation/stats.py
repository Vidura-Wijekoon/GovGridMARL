"""Statistical helpers shared by the evaluation scripts (m6-t9 refactor).

Before Month 6 every evaluation script carried its own copy of these three functions;
they now live here and are unit-tested once.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def ci95(x: Sequence[float]) -> float:
    """Half-width of the t-based 95 % confidence interval of the mean (0 for n < 2)."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    if a.size < 2:
        return 0.0
    from scipy import stats

    return float(stats.t.ppf(0.975, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta in [-1, 1]: P(a > b) - P(a < b)."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    return float(np.sign(x[:, None] - y[None, :]).mean())


def welch(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """(p-value of Welch's unequal-variance t-test, Cliff's delta); NaN p for n < 2."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size < 2 or y.size < 2:
        return float("nan"), cliffs_delta(x, y)
    from scipy import stats

    return float(stats.ttest_ind(x, y, equal_var=False).pvalue), cliffs_delta(x, y)


def auc(scores_pos: Sequence[float], scores_neg: Sequence[float]) -> float:
    """Area under the ROC curve from two score samples (Mann-Whitney form, ties count 1/2)."""
    p, n = np.asarray(scores_pos, dtype=float), np.asarray(scores_neg, dtype=float)
    if p.size == 0 or n.size == 0:
        return float("nan")
    d = p[:, None] - n[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


# --------------------------------------------------------------------------- #
# Robust aggregates for small numbers of training runs (December 2026 revision) #
# --------------------------------------------------------------------------- #
# With 3-5 seeds a t-interval is very wide (multiplier 4.30 at n = 3) and the mean is
# fragile. The functions below follow Agarwal et al., "Deep reinforcement learning at the
# edge of the statistical precipice" (NeurIPS 2021): interquartile mean, and percentile
# bootstrap intervals stratified by task (here: by evaluation setting).


def iqm(x: Sequence[float]) -> float:
    """Interquartile mean: mean of the middle 50 % of the values (25 % trimmed mean)."""
    a = np.sort(np.asarray(x, dtype=float).ravel())
    a = a[~np.isnan(a)]
    if a.size == 0:
        return float("nan")
    from scipy import stats

    return float(stats.trim_mean(a, 0.25))


def bootstrap_ci(
    x, stat=np.mean, n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap interval of ``stat``.

    ``x`` is (runs,) or (runs, tasks). With two dimensions runs are resampled independently
    within each task column (stratified bootstrap) and ``stat`` is applied to the resample.
    """
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    n, k = a.shape
    if n < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n, k))
    samples = np.take_along_axis(np.broadcast_to(a, (n_boot, n, k)), idx, axis=1)
    vals = np.array([stat(s) for s in samples])
    lo, hi = np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control for many comparisons)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def zero_event_upper_bound(n_trials: int, level: float = 0.95) -> float:
    """Upper confidence limit of an event rate when 0 events were seen in ``n_trials``.

    Exact (Clopper-Pearson) form, ``1 - (1 - level) ** (1 / n)``; about 3 / n at 95 %
    ("rule of three"). "Zero violations in n hours" should be reported with this number.
    """
    if n_trials <= 0:
        return 1.0
    return float(1.0 - (1.0 - level) ** (1.0 / n_trials))


__all__ = [
    "ci95",
    "cliffs_delta",
    "welch",
    "auc",
    "iqm",
    "bootstrap_ci",
    "holm",
    "zero_event_upper_bound",
]
