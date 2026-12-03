"""Tests for evaluation metrics."""

import math

import pytest

from govgridmarl.evaluation import episode_return, peak_reduction


def test_peak_reduction_pct():
    assert math.isclose(peak_reduction(100.0, 85.0), 15.0)


def test_peak_reduction_requires_positive_baseline():
    with pytest.raises(ValueError):
        peak_reduction(0.0, 1.0)


def test_episode_return_undiscounted():
    assert episode_return([1, 1, 1, 1]) == 4.0


def test_episode_return_discounted():
    # 1 + 0.5*1 = 1.5
    assert math.isclose(episode_return([1, 1], gamma=0.5), 1.5)


def test_stats_helpers():
    from govgridmarl.evaluation import auc, ci95, cliffs_delta, welch

    assert ci95([1.0]) == 0.0
    assert ci95([1.0, 2.0, 3.0]) == pytest.approx(4.302652729911275 * 1.0 / 3**0.5)
    assert cliffs_delta([3, 4], [1, 2]) == 1.0 and cliffs_delta([1, 2], [1, 2]) == 0.0
    p, d = welch([1.0, 1.1, 0.9, 1.05], [2.0, 2.1, 1.9, 2.05])
    assert p < 0.001 and d == -1.0
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0 and auc([0.5], [0.5]) == 0.5
