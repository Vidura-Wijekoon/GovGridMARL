"""Explainable AI for agent decisions (Phase 3, Month 8)."""

from govgridmarl.explainability.shap_explainer import (
    Explanation,
    ShapExplainer,
    deletion,
    describe,
    feature_groups,
    fidelity_curve,
    shapley_matrix,
    subset_index,
    sufficiency,
)

__all__ = [
    "Explanation",
    "ShapExplainer",
    "deletion",
    "describe",
    "feature_groups",
    "fidelity_curve",
    "shapley_matrix",
    "subset_index",
    "sufficiency",
]
