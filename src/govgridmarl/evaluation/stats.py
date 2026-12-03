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


__all__ = ["ci95", "cliffs_delta", "welch", "auc"]
