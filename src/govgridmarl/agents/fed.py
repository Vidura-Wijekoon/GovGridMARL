"""Federated independent PPO with optional differential privacy (tasks m7-t1 .. m7-t6).

Why not federate MAPPO directly
-------------------------------
MAPPO's critic is trained on the global state, i.e. on every household's private data.
That is fine in a central simulator but contradicts "raw data never leaves the home".
The federated learner therefore uses the IPPO input regime: actor **and** critic of a
household see only that household's observation (its own load, burden and previous action
plus the tariff / network broadcast that the DSO publishes to everyone). Phase 1 showed
IPPO and MAPPO to be statistically indistinguishable on this problem, so the price of the
decentralised critic is small; it is measured again here (m7-t3).

One round (simulated in-process, as declared in the scope note)
----------------------------------------------------------------
1. every client ``i`` receives the global model;
2. it trains locally on its own trajectories of this round only
   (``local_epochs`` x ``local_minibatches`` clipped-PPO steps), or - with DP enabled -
   takes ``dp.local_steps`` DP-SGD steps in which the gradient of each household-day is
   clipped to ``dp.max_grad_norm`` and Gaussian noise is added (see ``privacy/dp.py``);
3. it returns the model difference ``delta_i``;
4. the server averages the differences (FedAvg) and updates the global model.

Safety is provided by the action mask (deterministic, local, no data exchange), which is
why no cost critic is federated. The shared reward terms use aggregate quantities
(aggregate residential load, mean burden) that the aggregator publishes; secure
aggregation of those is outside the scope of the thesis.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap
from torch.nn.utils import parameters_to_vector

from govgridmarl.agents.ppo_core import PPOFamilyAgent
from govgridmarl.privacy.dp import GaussianRDPAccountant, epsilon_for, noise_for_epsilon
from govgridmarl.privacy.fedavg import apply_delta, fedavg


class FedIPPOAgent(PPOFamilyAgent):
    """FedAvg over per-household IPPO learners, with optional record-level DP-SGD."""

    mode = "ippo_fed"
    team_reward = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.cfg.share_params:
            raise ValueError("FedIPPOAgent federates one shared model (share_params must be true)")
        ex = self.cfg.extra
        self.local_epochs = int(ex.get("local_epochs", 4))
        self.local_minibatches = int(ex.get("local_minibatches", 4))
        self.local_lr = float(ex.get("local_lr", self.cfg.lr))
        self.server_lr = float(ex.get("server_lr", 1.0))
        self.episode_len = int(ex.get("episode_len", 24))
        dp = dict(ex.get("dp") or {})
        self.dp_enabled = bool(dp.get("enabled", False))
        self.dp_clip = float(dp.get("max_grad_norm", 1.0))
        self.dp_delta = float(dp.get("delta", 1e-5))
        self.dp_steps = int(dp.get("local_steps", 4))
        self.dp_adv_scale = float(dp.get("adv_scale", 0.05))
        self.dp_lr = float(dp.get("lr", 1e-3))
        self.dp_optimizer = str(dp.get("optimizer", "sgd"))
        self.dp_lr_decay = float(dp.get("lr_decay", 1.0))  # per round; costs no privacy
        self.dp_sigma = 0.0
        self.eps_record = float("inf")
        if self.dp_enabled:
            nm = dp.get("noise_multiplier")
            if nm is None:
                nm = noise_for_epsilon(
                    float(dp.get("target_epsilon", 1.0)), self.dp_steps, self.dp_delta
                )
            self.dp_sigma = float(nm)
            self.eps_record = epsilon_for(self.dp_sigma, self.dp_steps, self.dp_delta)
        self.accountant = GaussianRDPAccountant(self.dp_delta)  # cumulative over rounds
        self._noise_gen = torch.Generator(device="cpu").manual_seed(int(ex.get("dp_seed", 0)))
        self.last_round: dict = {}

    # ------------------------------------------------------------ client side
    def _client_x(self, obs_i: torch.Tensor, i: int) -> torch.Tensor:
        """Actor/critic input of client ``i``: own observation + its id one-hot."""
        ids = self._eye[i].expand(*obs_i.shape[:-1], self.n_agents)
        return torch.cat([obs_i, ids], dim=-1)

    def _loss(self, pa, pc, x, act, oldlp, adv, ret, mask):
        net, cfg = self.nets[0], self.cfg
        logits = functional_call(net.actor, pa, (x,))
        logits = logits.masked_fill(~mask, -1e9)
        logp_all = F.log_softmax(logits, dim=-1)
        logp = logp_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        ratio = torch.exp(logp - oldlp)
        pg = -torch.min(
            ratio * adv, torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
        ).mean()
        v = functional_call(net.critic, pc, (x,)).squeeze(-1)
        v_loss = 0.5 * ((v - ret) ** 2).mean()
        p = logp_all.exp()
        ent = -(p * torch.where(mask, logp_all, torch.zeros_like(logp_all))).sum(-1).mean()
        return pg + cfg.value_coef * v_loss - cfg.entropy_coef * ent

    def client_tensors(self, batch: dict, i: int) -> dict:
        """Client ``i``'s slice of a flattened rollout batch, as tensors."""
        t = lambda k, dt=torch.float32: torch.as_tensor(
            batch[k][:, i], dtype=dt, device=self.device
        )
        d = {
            "x": self._client_x(t("obs"), i),
            "act": t("actions", torch.long),
            "oldlp": t("logp"),
            "adv": t("advantages"),
            "ret": t("returns"),
        }
        if "masks" in batch:
            d["mask"] = t("masks", torch.bool)
        else:
            d["mask"] = torch.ones(
                d["x"].shape[0], self.n_actions, dtype=torch.bool, device=self.device
            )
        return d

    def _episodes(self, d: dict, shape) -> dict:
        """Regroup a client's (T*E, ...) samples into household-days (n_ep, L, ...)."""
        T, E = int(shape[0]), int(shape[1])
        L = self.episode_len
        if T % L:
            raise ValueError(f"n_steps ({T}) must be a multiple of the episode length ({L})")
        out = {}
        for k, v in d.items():
            v = v.reshape((T, E) + v.shape[1:]).transpose(0, 1)  # (E, T, ...)
            out[k] = v.reshape((E * (T // L), L) + v.shape[2:])
        return out

    def episode_grads(self, ep: dict, net=None) -> torch.Tensor:
        """Per-household-day gradient of the local loss, (n_ep, n_params), in parameter order."""
        net = net or self.nets[0]
        pa = {k: v.detach() for k, v in net.actor.named_parameters()}
        pc = {k: v.detach() for k, v in net.critic.named_parameters()}
        adv = ep["adv"] / self.dp_adv_scale
        ga, gc = vmap(grad(self._loss, argnums=(0, 1)), in_dims=(None, None, 0, 0, 0, 0, 0, 0))(
            pa, pc, ep["x"], ep["act"], ep["oldlp"], adv, ep["ret"], ep["mask"]
        )
        n = ep["x"].shape[0]
        parts = [ga[k].reshape(n, -1) for k, _ in net.actor.named_parameters()]
        parts += [gc[k].reshape(n, -1) for k, _ in net.critic.named_parameters()]
        return torch.cat(parts, dim=1)

    def client_update(self, d: dict, shape, dp: bool | None = None, sigma: float | None = None):
        """Local training of one client from the current global model.

        Returns ``(delta, info)``: the flat model difference and diagnostics. The global
        model is not modified.
        """
        dp = self.dp_enabled if dp is None else dp
        sigma = self.dp_sigma if sigma is None else float(sigma)
        local = copy.deepcopy(self.nets[0])
        start = parameters_to_vector(local.parameters()).detach().clone()
        info = {"grad_norm": float("nan"), "clip_frac": float("nan")}
        if not dp:
            opt = torch.optim.Adam(local.parameters(), lr=self.local_lr, eps=1e-5)
            adv = d["adv"]
            if self.cfg.normalize_advantage:  # client-local statistics only
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            M = d["x"].shape[0]
            mb = max(1, M // self.local_minibatches)
            for _ in range(self.local_epochs):
                perm = torch.randperm(M, device=self.device)
                for s in range(0, M, mb):
                    idx = perm[s : s + mb]
                    pa, pc = (
                        dict(local.actor.named_parameters()),
                        dict(local.critic.named_parameters()),
                    )
                    loss = self._loss(
                        pa,
                        pc,
                        d["x"][idx],
                        d["act"][idx],
                        d["oldlp"][idx],
                        adv[idx],
                        d["ret"][idx],
                        d["mask"][idx],
                    )
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(local.parameters(), self.cfg.max_grad_norm)
                    opt.step()
        else:
            ep = self._episodes(d, shape)
            n = ep["x"].shape[0]
            lr = self.dp_lr * self.dp_lr_decay**self.n_updates
            if self.dp_optimizer == "adam":
                opt = torch.optim.Adam(local.parameters(), lr=lr, eps=1e-5)
            else:  # plain SGD: the Gaussian noise averages out over steps, rounds and clients
                opt = torch.optim.SGD(local.parameters(), lr=lr)
            norms_all, clipped = [], []
            for _ in range(self.dp_steps):
                g = self.episode_grads(ep, local)  # (n, P)
                norms = g.norm(dim=1)
                factor = (self.dp_clip / (norms + 1e-12)).clamp(max=1.0)
                total = (g * factor[:, None]).sum(dim=0)
                if sigma > 0:
                    total = total + sigma * self.dp_clip * torch.randn(
                        total.shape, generator=self._noise_gen
                    ).to(total)
                noisy = total / n
                opt.zero_grad()
                offset = 0
                for p in local.parameters():
                    k = p.numel()
                    p.grad = noisy[offset : offset + k].reshape(p.shape).clone()
                    offset += k
                opt.step()
                norms_all.append(float(norms.mean()))
                clipped.append(float((norms > self.dp_clip).float().mean()))
            info = {"grad_norm": float(np.mean(norms_all)), "clip_frac": float(np.mean(clipped))}
        delta = parameters_to_vector(local.parameters()).detach() - start
        return delta, info

    # ------------------------------------------------------------ server side
    def update(self, batch: dict) -> dict:
        shape = batch.get("rollout_shape")
        if shape is None:
            raise KeyError("FedIPPOAgent.update needs batch['rollout_shape'] = (T, E)")
        deltas, infos = [], []
        for i in range(self.n_agents):
            delta, info = self.client_update(self.client_tensors(batch, i), shape)
            deltas.append(delta)
            infos.append(info)
        agg = fedavg(deltas)
        apply_delta(self.nets[0], agg, self.server_lr)
        self.n_updates += 1
        eps_cum = float("inf")
        if self.dp_enabled:
            eps_cum = self.accountant.step(self.dp_sigma, self.dp_steps)
        # diagnostics on the new global model (same keys as the centralised PPO update)
        with torch.no_grad():
            to = lambda k, dt=torch.float32: torch.as_tensor(batch[k], dtype=dt, device=self.device)
            masks = to("masks", torch.bool) if "masks" in batch else None
            dist, _ = self._forward(to("obs"), to("state"), mask=masks)
            logp = dist.log_prob(to("actions", torch.long))
            ratio = torch.exp(logp - to("logp"))
            stats = {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": float(dist.entropy().mean()),
                "approx_kl": float(((ratio - 1) - torch.log(ratio)).mean()),
                "clip_frac": float(((ratio - 1).abs() > self.cfg.clip_eps).float().mean()),
            }
        dn = torch.stack([d.norm() for d in deltas])
        stats.update(
            {
                "fed_delta_norm": float(dn.mean()),
                "fed_agg_norm": float(agg.norm()),
                "dp_sigma": self.dp_sigma,
                "dp_epsilon_record": self.eps_record if self.dp_enabled else float("inf"),
                "dp_epsilon_cumulative": eps_cum,
                "dp_grad_norm": float(np.nanmean([x["grad_norm"] for x in infos]))
                if self.dp_enabled
                else float("nan"),
                "dp_clip_frac": float(np.nanmean([x["clip_frac"] for x in infos]))
                if self.dp_enabled
                else float("nan"),
            }
        )
        self.last_round = stats
        return stats

    # ------------------------------------------------------------ io
    def extra_state(self) -> dict:
        return {
            "dp_enabled": self.dp_enabled,
            "dp_sigma": self.dp_sigma,
            "eps_record": self.eps_record,
            "accountant": self.accountant.state_dict(),
        }

    def load_extra_state(self, extra: dict) -> None:
        if "accountant" in extra:
            self.accountant.load_state_dict(extra["accountant"])


__all__ = ["FedIPPOAgent"]
