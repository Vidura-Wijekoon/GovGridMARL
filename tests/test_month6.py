"""Month-6 features: action mask, IEEE-118 case, population decoupling, real-data loader."""

from pathlib import Path

import numpy as np
import pytest

from govgrid_envs import GridMARLEnv
from govgridmarl.agents import make_agent
from govgridmarl.training import Trainer

LCL = Path(__file__).resolve().parents[1] / "data" / "processed" / "lcl_profiles.npz"


def _fast_env(**kw):
    return GridMARLEnv(n_households=6, seed=0, use_power_flow=False, day_variability=0.0, **kw)


# --- action mask (m6-t1) ---------------------------------------------------------
def test_mask_allows_level_zero_and_blocks_violations():
    e = _fast_env()
    e.reset(seed=1)
    while e.agents:
        m = e.action_mask()
        assert m.shape == (6, e.n_levels) and m[:, 0].all()
        # always take the most aggressive level the mask allows
        acts = {a: int(np.flatnonzero(m[i]).max()) for i, a in enumerate(e.possible_agents)}
        _, _, _, _, info = e.step(acts)
    ep = info["household_0"]["episode"]
    assert ep["violations_by_constraint"]["comfort"] == 0
    assert ep["peak_reduction_pct"] > 3.0  # the shield still leaves useful flexibility


def test_unmasked_greedy_violates_comfort():
    e = _fast_env()
    e.reset(seed=1)
    while e.agents:
        _, _, _, _, info = e.step({a: e.n_levels - 1 for a in e.agents})
    assert info["household_0"]["episode"]["violations_by_constraint"]["comfort"] > 0


def test_masked_agent_never_samples_forbidden_actions(tmp_path):
    e = _fast_env()
    e.reset(seed=0)
    ag = make_agent(
        "mappo",
        17,
        e.state_dim,
        6,
        e.n_levels,
        cfg={"hidden": [16], "n_epochs": 1, "action_mask": True},
    )
    obs = np.stack([e._obs(i) for i in range(6)])
    mask = np.zeros((6, e.n_levels), bool)
    mask[:, 0] = True
    mask[:, 2] = True
    for _ in range(20):
        a, _, _ = ag.act(obs, e.state(), mask=mask)
        assert set(np.unique(a)) <= {0, 2}
    tr = Trainer(
        lambda: _fast_env(),
        ag,
        tmp_path / "m",
        n_envs=2,
        n_steps=24,
        total_timesteps=96,
        eval_every=2,
        eval_episodes=1,
        tracker=None,
    )
    tr.fit()
    assert tr.use_mask
    assert all(h["violation_rate"] == 0.0 for h in tr.history if h["episodes"])


# --- comfort scale (m6-t5) ---------------------------------------------------------
def test_comfort_scale_changes_the_bound():
    a, b = _fast_env(), _fast_env(comfort_scale=0.5)
    assert np.allclose(b.comfort_tol, 0.5 * a.comfort_tol)


# --- IEEE-118 (m6-t1) ----------------------------------------------------------------
@pytest.mark.slow
def test_ieee118_nominal_day_is_feasible():
    e = GridMARLEnv(
        n_households=20, case="ieee118", seed=0, homes_per_agent=6000, v_min=0.94, rating_factor=1.1
    )
    assert e._pf.n_bus == 118 and len(set(e.household_buses)) == 20
    assert e._pf.backend == "numpy"  # LightSim2Grid is not validated on case118
    e.reset(seed=1, options={"day_scale": 1.0})
    lm = []
    while e.agents:
        _, _, _, _, info = e.step({a: 0 for a in e.agents})
        i0 = info["household_0"]
        assert i0["pf_converged"]
        lm.append(i0["loading_max"])
    assert max(lm) <= 1.0 and info["household_0"]["episode"]["violations"] == 0


# --- real data (m6-t4) -----------------------------------------------------------------
@pytest.mark.skipif(not LCL.exists(), reason="run scripts/build_lcl_dataset.py first")
def test_lcl_loader_builds_stratified_clusters():
    from govgridmarl.data import GROUPS, load_lcl

    ds = load_lcl(14, 24, seed=42)
    assert ds.base_kw.shape == (14, 24) and (ds.base_kw > 0).all()
    assert set(ds.groups) <= set(GROUPS) and len(set(ds.groups)) == 3
    assert (ds.flexible_kw <= ds.base_kw + 1e-12).all()
    e = ds.daily_energy_kwh()
    assert 4.0 < e.mean() < 25.0  # London winter weekday household energy
    assert 16 <= int(ds.base_kw.sum(axis=0).argmax()) <= 21  # evening peak
    again = load_lcl(14, 24, seed=42)
    assert np.allclose(ds.base_kw, again.base_kw)
    env = GridMARLEnv(n_households=14, seed=0, dataset=ds, use_power_flow=False)
    env.reset(seed=0)
    assert env.state().shape[0] == env.state_dim
