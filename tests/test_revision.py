"""December 2026 revision: distribution feeder, real calendar days, optimisation baseline, statistics."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from govgrid_envs import GridMARLEnv
from govgridmarl.baselines import env_day_inputs, fixed_schedule, optimal_plan, run_plan
from govgridmarl.data import generate_profiles, household_split
from govgridmarl.evaluation import bootstrap_ci, holm, iqm, zero_event_upper_bound

warnings.filterwarnings("ignore")


def feeder_env(**kw):
    args = dict(
        n_households=32,
        case="feeder33",
        horizon=48,
        rebound_steps=4,
        residential_mw=2.0,
        background_factor=0.2,
        v_min=0.95,
        pf_backend="numpy",
        seed=0,
    )
    args.update(kw)
    return GridMARLEnv(**args)


def rollout(env, level, seed=1, **opts):
    env.reset(seed=seed, options={"day_scale": 1.0, **opts})
    vm = []
    while env.agents:
        m = env.action_mask()
        act = {
            a: (int(np.flatnonzero(m[i]).max()) if level else 0) for i, a in enumerate(env.agents)
        }
        _, _, _, _, info = env.step(act)
        vm.append(info["household_0"]["vm_min"])
    return np.array(vm), info["household_0"]["episode"]


def test_feeder_numpy_solver_matches_pandapower():
    from govgrid_envs.ieee14 import Ieee14PowerFlow

    nom = np.full(32, 0.08)
    a = Ieee14PowerFlow(32, 1.5, backend="numpy", case="feeder33", nominal_household_mw=nom)
    b = Ieee14PowerFlow(32, 1.5, backend="pandapower", case="feeder33", nominal_household_mw=nom)
    assert a.n_bus == 33 and len(a.net.line) == 32 and len(a.net.trafo) == 0
    rng = np.random.default_rng(0)
    for _ in range(5):
        hp, bg = rng.uniform(0.01, 0.12, 32), rng.uniform(0.1, 0.5)
        ra, rb = a.solve(hp, bg), b.solve(hp, bg)
        assert ra.converged and rb.converged
        assert np.abs(ra.vm_pu - rb.vm_pu).max() < 1e-6
        assert np.abs(ra.line_loading - rb.line_loading).max() < 1e-6


def test_feeder_sizing_and_agents_move_the_voltage():
    env = feeder_env()
    # clusters are sized so that the mean-day coincident residential peak is residential_mw
    agg = (env.dataset.base_kw * env.homes[:, None]).sum(axis=0) / 1000.0
    assert agg.max() == pytest.approx(2.0, rel=1e-2)
    assert env.homes.max() / env.homes.min() > 3  # big buses host big clusters
    vm0, ep0 = rollout(env, 0)
    vm1, ep1 = rollout(env, 1)
    # the binding limit of a distribution feeder: the evening peak is below v_min without control
    assert (vm0 < env.v_min).sum() >= 2
    assert ep0["violations_by_constraint"]["voltage"] == int((vm0 < env.v_min).sum())
    # and, unlike on IEEE-14, the agents' actions change the network outcome
    assert vm1[vm0.argmin()] > vm0.min() + 1e-3
    assert ep1["peak_reduction_pct"] > 3.0 and ep1["violations_by_constraint"]["comfort"] == 0


def test_real_day_bank_is_replayed_without_synthetic_noise():
    ds = generate_profiles(14, 24, seed=3)
    rng = np.random.default_rng(0)
    bank = ds.base_kw[:, None, :] * rng.uniform(0.7, 1.3, size=(14, 5, 1))
    frac = ds.flexible_kw / ds.base_kw
    ds = dataclasses.replace(
        ds, day_bank=bank, flex_frac=frac, day_labels=[f"d{k}" for k in range(5)]
    )
    env = GridMARLEnv(n_households=14, dataset=ds, use_power_flow=False, seed=0)
    env.reset(seed=5, options={"day": 3})
    assert np.array_equal(env._base, bank[:, 3]) and np.allclose(env._flex, bank[:, 3] * frac)
    env.reset(seed=5)
    d1 = env._day
    env.reset(seed=5)
    assert env._day == d1 and 0 <= d1 < 5  # the day drawn is a function of the seed only
    while env.agents:
        _, _, _, _, info = env.step(dict.fromkeys(env.agents, 0))
    assert info["household_0"]["episode"]["day"] == d1


def test_uniform_homes_keep_phase1_numbers():
    env = GridMARLEnv(n_households=14, seed=42, pf_backend="numpy")
    assert env._uniform_homes and np.all(env.homes == 2000)
    _, ep = rollout(env, 0, seed=10_000)
    assert ep["peak_reduction_pct"] == 0.0 and ep["base_peak_mw"] == pytest.approx(23.2, abs=1.5)


def test_optimal_plan_is_feasible_and_bounds_other_controllers():
    env = GridMARLEnv(n_households=14, seed=42, pf_backend="numpy")
    base, flex = env_day_inputs(env, seed=10_000)
    plan = optimal_plan(base, flex, env.homes, env.comfort_tol, time_limit=30)
    ep = run_plan(env, plan.actions, seed=10_000)
    assert ep["violations_by_constraint"]["comfort"] == 0
    assert ep["peak_reduction_pct"] == pytest.approx(plan.peak_reduction_pct, abs=1e-6)
    assert plan.bound_peak_reduction_pct >= plan.peak_reduction_pct - 0.05
    _, greedy = rollout(env, 1, seed=10_000)
    assert plan.peak_reduction_pct >= greedy["peak_reduction_pct"] - 1e-9
    assert plan.peak_reduction_pct > 18.0  # the learners' 15.5 % is well inside the optimum


def test_fixed_schedule_never_beats_the_per_day_optimum():
    env = GridMARLEnv(n_households=14, seed=42, pf_backend="numpy")
    days = [env_day_inputs(env, seed=s) for s in (1, 2, 3)]
    sched = fixed_schedule(days, env.homes, env.comfort_tol, time_limit=30)
    best = np.mean(
        [
            optimal_plan(b, f, env.homes, env.comfort_tol, time_limit=30).bound_peak_reduction_pct
            for b, f in days
        ]
    )
    assert 0.0 < sched.peak_reduction_pct <= best + 0.05


def test_robust_statistics():
    assert iqm([0, 1, 2, 3, 4, 5, 6, 100]) == pytest.approx(3.5)
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert zero_event_upper_bound(100) == pytest.approx(0.0295, abs=5e-4)
    assert zero_event_upper_bound(480) == pytest.approx(3 / 480, rel=0.01)
    x = np.random.default_rng(0).normal(10, 1, size=10)
    lo, hi = bootstrap_ci(x, n_boot=2000)
    assert lo < x.mean() < hi and hi - lo < 2.0
    lo2, hi2 = bootstrap_ci(np.stack([x, x + 1], axis=1), stat=iqm, n_boot=500)
    assert lo2 < iqm(np.stack([x, x + 1], axis=1)) < hi2


def test_household_split_is_deterministic_and_disjoint():
    ids = [f"MAC{i:06d}" for i in range(5000)]
    s1, s2 = household_split(ids), household_split(ids)
    assert np.array_equal(s1, s2)
    share = {k: float((s1 == k).mean()) for k in ("train", "val", "test")}
    assert share["train"] == pytest.approx(0.6, abs=0.03)
    assert share["val"] == pytest.approx(0.2, abs=0.03) and share["test"] == pytest.approx(
        0.2, abs=0.03
    )


_LCL = __import__("pathlib").Path(__file__).resolve().parents[1] / "data/processed/lcl_daily.npz"
_AUS = _LCL.with_name("ausgrid_daily.npz")


@pytest.mark.slow
@pytest.mark.skipif(not _LCL.exists(), reason="needs scripts/build_lcl_daily.py output")
def test_lcl_daily_splits_share_no_household_and_no_day():
    from govgridmarl.data import load_lcl_daily
    from govgridmarl.data.loaders import _npz

    ds = {s: load_lcl_daily(32, 48, seed=0, split=s) for s in ("train", "val", "test")}
    days = [set(d.day_labels) for d in ds.values()]
    assert not (days[0] & days[1]) and not (days[0] & days[2]) and not (days[1] & days[2])
    for d in ds.values():
        assert d.day_bank.shape[0] == 32 and d.day_bank.shape[2] == 48 and d.day_bank.shape[1] >= 20
        assert not np.isnan(d.day_bank).any() and (d.day_bank > 0).all()
        assert np.allclose(d.base_kw, d.day_bank.mean(axis=1))
        assert all(pd_ts[5:7] in ("11", "12", "01", "02") for pd_ts in d.day_labels)
    z = _npz(str(_LCL))
    split = household_split(z["ids"])
    assert set(split) == {"train", "val", "test"}  # one label per household: pools are disjoint
    # real days differ from each other (no synthetic average): the daily peak varies
    peak = ds["train"].day_bank.sum(axis=0).max(axis=1)
    assert peak.std() / peak.mean() > 0.03


@pytest.mark.skipif(not _AUS.exists(), reason="needs scripts/build_ausgrid_dataset.py output")
def test_ausgrid_loader_and_feeder_episode():
    from govgridmarl.data import load_ausgrid

    ds = load_ausgrid(32, 48, seed=0, split="val")
    assert ds.day_bank.shape[0] == 32 and not np.isnan(ds.day_bank).any()
    env = feeder_env(dataset=ds, residential_mw=1.9)
    _, ep = rollout(env, 1, day=0)
    assert ep["day"] == 0 and ep["violations_by_constraint"]["comfort"] == 0
    assert ep["peak_reduction_pct"] != 0.0


def test_runmax_reward_sums_to_the_daily_peak_reduction():
    """peak_form='runmax': the team return of a day is the fall of that day's peak."""
    from govgrid_envs.grid_marl_env import RUNMAX_SCALE

    w = {"peak": 1.0, "cost": 0.0, "comfort": 0.0, "fairness": 0.0, "safety": 0.0}
    env = feeder_env(peak_form="runmax", reward_weights=w, use_power_flow=False)
    rng = np.random.default_rng(3)
    env.reset(seed=5)
    ret, own, acts = 0.0, 0.0, []
    while env.agents:
        m = env.action_mask()
        act = {a: int(rng.choice(np.flatnonzero(m[i]))) for i, a in enumerate(env.agents)}
        acts.append(act)
        _, rew, _, _, info = env.step(act)
        ret += info["household_0"]["team_reward"]
        own += rew["household_0"]
    ep = info["household_0"]["episode"]
    homes_kw = env.homes.sum() * env._p_ref_home / 1000.0  # MW at the reference load
    cut_mw = ep["base_peak_mw"] * ep["peak_reduction_pct"] / 100.0
    assert ret == pytest.approx(RUNMAX_SCALE * cut_mw / homes_kw, rel=1e-6, abs=1e-9)
    # difference reward of agent 0 = N * (daily peak without its actions - daily peak)
    env.reset(seed=5)
    for act in acts:
        _, _, _, _, info0 = env.step({**act, "household_0": 0})
    ep0 = info0["household_0"]["episode"]
    peak = ep["base_peak_mw"] * (1 - ep["peak_reduction_pct"] / 100.0)
    peak0 = ep0["base_peak_mw"] * (1 - ep0["peak_reduction_pct"] / 100.0)
    assert own == pytest.approx(32 * RUNMAX_SCALE * (peak0 - peak) / homes_kw, rel=1e-6, abs=1e-9)
    # doing nothing scores zero (up to rounding), as with the quadratic form
    env.reset(seed=5)
    while env.agents:
        _, _, _, _, info = env.step(dict.fromkeys(env.agents, 0))
        assert abs(info["household_0"]["team_reward"]) < 1e-9
    with pytest.raises(ValueError):
        feeder_env(peak_form="max")


def test_grid_replay_records_what_the_environment_did():
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for sub in ("experiments", "scripts"):
        if str(root / sub) not in sys.path:
            sys.path.insert(0, str(root / sub))
    from grid_replay_page import low_flags

    from grid_replay import replay, shield

    env = feeder_env()
    none = replay(env, 3, lambda obs, t, mask: np.zeros(32, dtype=int))
    assert none["cut"] == 0 and none["res"] == none["base"]
    assert len(none["vm"]) == 48 and len(none["vm"][0]) == 33 and len(none["lv"][0]) == 32
    full = replay(env, 3, lambda obs, t, mask: shield(np.full(32, 4), mask))
    assert full["base"] == none["base"] and full["res"] != none["res"]
    for r in (none, full):  # the flags are the environment's own count, half-hour by half-hour
        assert r["low"].count("1") == r["lowv"]
        rounded = dict(r)
        del rounded["low"]  # older recordings: rebuilt from the rounded voltages and the count
        flags, unresolved = low_flags(rounded, env.v_min)
        assert unresolved or flags == r["low"]
    m = np.array([[True, True, False, True, False]])
    assert shield(np.array([4]), m)[0] == 3 and shield(np.array([2]), m)[0] == 1
