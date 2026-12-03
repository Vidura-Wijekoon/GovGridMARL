"""Shapley explainer and fidelity metrics (m8-t1 .. m8-t4)."""

import itertools
import math

import numpy as np
import pytest
import torch

from govgrid_envs import GridMARLEnv
from govgridmarl.agents import make_agent
from govgridmarl.explainability import (
    ShapExplainer,
    describe,
    fidelity_curve,
    shapley_matrix,
    subset_index,
)


def test_shapley_matrix_matches_definition():
    n = 4
    rng = np.random.default_rng(0)
    v = rng.normal(size=2**n)
    phi = shapley_matrix(n) @ v
    ref = np.zeros(n)
    for g in range(n):
        others = [j for j in range(n) if j != g]
        for r in range(n):
            for S in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                ref[g] += w * (v[subset_index(S + (g,))] - v[subset_index(S)])
    assert np.allclose(phi, ref)
    assert phi.sum() == pytest.approx(v[-1] - v[0])  # efficiency


def _setup(mode="ippo", share=True):
    env = GridMARLEnv(n_households=4, seed=0, use_power_flow=False)
    obs, _ = env.reset(seed=0)
    rows, ids = [], []
    for _ in range(6):
        o = np.stack([obs[a] for a in env.possible_agents])
        rows.append(o)
        ids.append(np.arange(4))
        obs, *_ = env.step({a: int(env.action_space(a).sample()) for a in env.agents})
    rows, ids = np.concatenate(rows), np.concatenate(ids)
    torch.manual_seed(0)
    ag = make_agent(
        mode, 17, env.state_dim, 4, env.n_levels, cfg={"hidden": [16], "share_params": share}
    )
    return ag, rows, ids


@pytest.mark.parametrize("mode,share", [("ippo", True), ("mappo", True), ("ippo", False)])
def test_explainer_axioms(mode, share):
    ag, rows, ids = _setup(mode, share)
    ex = ShapExplainer(ag, rows[:12], ids[:12])
    assert ex.G == 15 and ex.names[-1] == "household identity"
    e = ex.explain(rows[20], int(ids[20]), keep_table=True)
    assert e.efficiency_gap() < 1e-5
    assert np.allclose(e.probs, ex.probs(rows[20:21], ids[20:21])[0], atol=1e-6)
    assert np.allclose(e.phi.sum(1).sum(), 0.0, atol=1e-5)  # probabilities sum to one
    assert e.attribution("curtailment").sum() == pytest.approx(e.output() - e.baseline(), abs=1e-5)
    # a group whose value equals every background value gets zero attribution (dummy axiom)
    bg = rows[:12].copy()
    bg[:, 5] = rows[20, 5]
    e2 = ShapExplainer(ag, bg, ids[:12]).explain(rows[20], int(ids[20]))
    assert abs(e2.attribution()[4]) < 1e-6
    # fidelity curve: all groups kept reproduces the decision, none kept is the baseline
    f = fidelity_curve(e.table, e.ranking())
    assert f["agree"][-1] == 1.0 and f["err"][-1] < 1e-9 and f["del_change"][0] < 1e-9
    assert f["del_change"][-1] == pytest.approx(abs(e.output() - e.baseline()), abs=1e-6)
    assert "Main drivers" in describe(e, level_step_pct=12.5)


def test_mask_is_context_and_forbidden_actions_get_nothing():
    ag, rows, ids = _setup()
    mask = np.array([True, True, False, False, False])
    e = ShapExplainer(ag, rows[:8], ids[:8]).explain(rows[15], int(ids[15]), mask=mask)
    assert e.probs[2:].max() < 1e-6 and np.abs(e.phi[:, 2:]).max() < 1e-6
    assert e.action in (0, 1) and "shield" in describe(e)


def test_matches_shap_library_exact():
    shap = pytest.importorskip("shap")
    ag, rows, ids = _setup()
    bg, x, i = rows[:6], rows[21], int(ids[21])
    ex = ShapExplainer(ag, bg, np.full(6, i), explain_identity=False)
    ours = ex.explain(x, i).attribution("curtailment")
    lv = np.arange(ag.n_actions) / (ag.n_actions - 1)
    f = lambda z: ex.probs(z, i) @ lv
    # the library on the raw 17 inputs with the same grouping (time = 2 inputs, group = 3 inputs)
    explainer = shap.explainers.Exact(f, shap.maskers.Independent(bg, max_samples=6))
    sv = explainer(x[None, :]).values[0]
    raw = np.array([sv[list(ix)].sum() for _, ix in ex.groups])
    single = [g for g, (_, ix) in enumerate(ex.groups) if len(ix) == 1]
    # grouped and ungrouped games differ only through the multi-input groups; totals agree
    assert raw.sum() == pytest.approx(ours.sum(), abs=1e-5)
    assert np.corrcoef(raw[single], ours[single])[0, 1] > 0.98
