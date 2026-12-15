"""Evaluation metrics and protocol (Phase 1+), Pareto tools and gate targets (Phase 2)."""

from govgridmarl.evaluation.metrics import episode_return, peak_reduction
from govgridmarl.evaluation.pareto import (
    coverage,
    hypervolume_2d,
    in_acceptable_region,
    non_dominated,
    pareto_front,
)
from govgridmarl.evaluation.stats import (
    auc,
    bootstrap_ci,
    ci95,
    cliffs_delta,
    holm,
    iqm,
    welch,
    zero_event_upper_bound,
)
from govgridmarl.evaluation.targets import PHASE2_TARGETS, TargetCheck, check_targets

__all__ = [
    "peak_reduction",
    "episode_return",
    "non_dominated",
    "pareto_front",
    "hypervolume_2d",
    "coverage",
    "in_acceptable_region",
    "PHASE2_TARGETS",
    "TargetCheck",
    "check_targets",
    "ci95",
    "cliffs_delta",
    "welch",
    "auc",
    "iqm",
    "bootstrap_ci",
    "holm",
    "zero_event_upper_bound",
]
