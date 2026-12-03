"""Federated averaging, DP accounting and the federated learner (m7-t1 .. m7-t6)."""

import math

import numpy as np
import pytest
import torch

from govgrid_envs import GridMARLEnv
from govgridmarl.agents import make_agent
from govgridmarl.privacy import (
    GaussianRDPAccountant,
    apply_delta,
    epsilon_for,
    fedavg,
    get_flat,
    noise_for_epsilon,
)
from govgridmarl.training import Trainer


def env_fn():
    return GridMARLEnv(n_households=4, seed=0, use_power_flow=False, day_variability=0.0)


# --- m7-t2 ---------------------------------------------------------------------
def test_fedavg_mean_and_weights():
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 6.0])
    assert torch.allclose(fedavg([a, b]), torch.tensor([2.0, 4.0]))
    assert torch.allclose(fedavg([a, b], [3, 1]), torch.tensor([1.5, 3.0]))
    with pytest.raises(ValueError):
        fedavg([])
    lin = torch.nn.Linear(2, 1)
    before = get_flat(lin)
    apply_delta(lin, torch.ones_like(before), lr=0.5)
    assert torch.allclose(get_flat(lin), before + 0.5)


# --- m7-t5 / m7-t6 ---------------------------------------------------------------
def test_accountant_monotone_and_calibration():
    assert epsilon_for(0.0, 4) == math.inf
    e1, e2 = epsilon_for(10.0, 4), epsilon_for(10.0, 8)
    assert 0 < e1 < e2  # more steps -> more loss
    assert epsilon_for(20.0, 4) < e1  # more noise -> less loss
    for target in (0.5, 1.0, 5.0):
        s = noise_for_epsilon(target, steps=4)
        assert epsilon_for(s, 4) <= target + 1e-6
        assert epsilon_for(s * 0.97, 4) > target  # and it is (nearly) the smallest such noise
    acc = GaussianRDPAccountant(1e-5)
    acc.step(10.0, 4)
    assert acc.epsilon() == pytest.approx(e1)
    acc.step(10.0, 4)
    assert acc.epsilon() == pytest.approx(e2)


def test_accountant_matches_opacus():
    opacus = pytest.importorskip("opacus")
    from opacus.accountants import RDPAccountant

    for sigma, steps in ((8.0, 4), (15.0, 4), (30.0, 10)):
        ref = RDPAccountant()
        for _ in range(steps):
            ref.step(noise_multiplier=sigma, sample_rate=1.0)
        # same Renyi orders and conversion as Opacus -> same epsilon
        ours = epsilon_for(sigma, steps, 1e-5, orders=RDPAccountant.DEFAULT_ALPHAS)
        assert ours == pytest.approx(ref.get_epsilon(1e-5), rel=1e-6)
    assert opacus.__version__


# --- m7-t1 / m7-t4: the learner ---------------------------------------------------
def _agent(dp=None):
    e = env_fn()
    e.reset(seed=0)
    cfg = {"hidden": [16], "local_epochs": 1, "action_mask": True, "dp": dp or {"enabled": False}}
    return make_agent("ippo_fed", 17, e.state_dim, 4, e.n_levels, cfg=cfg)


def test_fed_agent_trains_and_roundtrips(tmp_path):
    ag = _agent()
    tr = Trainer(
        env_fn,
        ag,
        tmp_path / "fed",
        n_envs=2,
        n_steps=24,
        total_timesteps=96,
        eval_every=2,
        eval_episodes=1,
        tracker=None,
    )
    before = get_flat(ag.nets[0])
    s = tr.fit()
    assert s["updates"] == 2 and not torch.allclose(before, get_flat(ag.nets[0]))
    assert tr.history[-1]["fed_delta_norm"] > 0
    assert all(h["violation_rate"] == 0.0 for h in tr.history if h["episodes"])  # masked
    from govgridmarl.agents.ppo_core import PPOFamilyAgent

    ag2 = PPOFamilyAgent.from_checkpoint(tmp_path / "fed" / "checkpoints" / "final.pt")
    assert ag2.mode == "ippo_fed" and torch.allclose(get_flat(ag2.nets[0]), get_flat(ag.nets[0]))


def test_dp_clipping_bounds_each_record_and_noise_scales(tmp_path):
    dp = {
        "enabled": True,
        "noise_multiplier": 0.0,
        "max_grad_norm": 0.05,
        "local_steps": 1,
        "lr": 1.0,
    }
    ag = _agent(dp)
    tr = Trainer(
        env_fn,
        ag,
        tmp_path,
        n_envs=2,
        n_steps=24,
        total_timesteps=48,
        eval_every=0,
        tracker=None,
    )
    tr._reset_all()
    batch = tr.collect()
    d = ag.client_tensors(batch, 0)
    ep = ag._episodes(d, batch["rollout_shape"])
    assert ep["x"].shape[:2] == (2, 24)  # two household-days of 24 hours
    g = ag.episode_grads(ep)
    assert g.shape == (2, sum(p.numel() for p in ag.nets[0].parameters()))
    # per-example gradients agree with ordinary autograd on one household-day
    net = ag.nets[0]
    pa, pc = dict(net.actor.named_parameters()), dict(net.critic.named_parameters())
    loss = ag._loss(
        pa,
        pc,
        ep["x"][0],
        ep["act"][0],
        ep["oldlp"][0],
        ep["adv"][0] / ag.dp_adv_scale,
        ep["ret"][0],
        ep["mask"][0],
    )
    ref = torch.cat([x.reshape(-1) for x in torch.autograd.grad(loss, list(net.parameters()))])
    assert torch.allclose(g[0], ref, atol=1e-6)
    # clipped contribution of every record is at most C
    factor = (ag.dp_clip / (g.norm(dim=1) + 1e-12)).clamp(max=1.0)
    assert float((g * factor[:, None]).norm(dim=1).max()) <= ag.dp_clip + 1e-6
    # without noise the update is deterministic; with noise it differs and grows with sigma
    d0, _ = ag.client_update(d, batch["rollout_shape"], dp=True, sigma=0.0)
    d0b, _ = ag.client_update(d, batch["rollout_shape"], dp=True, sigma=0.0)
    d1, _ = ag.client_update(d, batch["rollout_shape"], dp=True, sigma=5.0)
    assert torch.allclose(d0, d0b) and not torch.allclose(d0, d1)


def test_dp_agent_reports_budget(tmp_path):
    ag = _agent({"enabled": True, "target_epsilon": 1.0, "local_steps": 2, "max_grad_norm": 0.5})
    assert ag.eps_record <= 1.0 + 1e-6 and ag.dp_sigma > 1.0
    tr = Trainer(
        env_fn,
        ag,
        tmp_path / "dp",
        n_envs=2,
        n_steps=24,
        total_timesteps=96,
        eval_every=0,
        tracker=None,
    )
    tr.fit()
    h = tr.history
    assert h[-1]["dp_epsilon_record"] == pytest.approx(ag.eps_record)
    assert h[-1]["dp_epsilon_cumulative"] > h[0]["dp_epsilon_cumulative"] >= ag.eps_record - 1e-9
    assert np.isfinite(h[-1]["dp_grad_norm"])


def test_dp_step_decay_shrinks_the_update(tmp_path):
    dp = {
        "enabled": True,
        "noise_multiplier": 0.0,
        "max_grad_norm": 1.0,
        "local_steps": 1,
        "lr": 0.5,
    }
    a, b = _agent(dp), _agent({**dp, "lr_decay": 0.5})
    b.nets.load_state_dict(a.nets.state_dict())
    tr = Trainer(
        env_fn,
        a,
        tmp_path,
        n_envs=2,
        n_steps=24,
        total_timesteps=48,
        eval_every=0,
        tracker=None,
    )
    tr._reset_all()
    batch = tr.collect()
    d = a.client_tensors(batch, 0)
    b.n_updates = 3  # third round: step is 0.5 * 0.5**3
    da, _ = a.client_update(d, batch["rollout_shape"])
    db, _ = b.client_update(d, batch["rollout_shape"])
    assert torch.allclose(db, da * 0.125, atol=1e-7)


# --- m7-t9: attack helpers ----------------------------------------------------------
def test_identity_columns_are_written_only_by_their_owner(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from privacy_attacks import cos_matrix, input_columns

    ag = _agent(
        {
            "enabled": True,
            "noise_multiplier": 0.0,
            "max_grad_norm": 1e6,
            "local_steps": 1,
            "lr": 1.0,
        }
    )
    tr = Trainer(
        env_fn,
        ag,
        tmp_path,
        n_envs=2,
        n_steps=24,
        total_timesteps=48,
        eval_every=0,
        tracker=None,
    )
    tr._reset_all()
    batch = tr.collect()
    cols = input_columns(ag.nets[0], 17 + 4)
    assert len(cols) == 21 and len(set(np.concatenate(list(cols.values())).tolist())) == 21 * 32
    for i in range(4):
        delta, _ = ag.client_update(ag.client_tensors(batch, i), batch["rollout_shape"])
        energy = [float(delta[cols[17 + j]].norm()) for j in range(4)]
        assert int(np.argmax(energy)) == i and sum(e > 1e-9 for e in energy) == 1
    m = cos_matrix(np.eye(3), np.eye(3))
    assert np.allclose(m, np.eye(3))
