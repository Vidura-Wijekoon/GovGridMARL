"""Privacy attacks on the federated learner and their reduction under DP (m7-t9, m7-t10).

Threat model
------------
An honest-but-curious aggregator (no secure aggregation) that sees every client's model
update in every round, knows the global model and the training code, and wants to learn
something about a household. Three attacks, each run against the same client data under

* ``fedavg``   the non-private local update (Adam, several epochs),
* ``fedsgd``   one plain gradient step (no clipping, no noise),
* ``clip``     per-household-day clipping only (epsilon = infinity),
* ``eps=..``   clipping + Gaussian noise calibrated to that per-household-day epsilon.

1. **Membership inference** - "was this household-day in the client's batch?" Members are
   the client's household-days of the round, non-members are fresh days of the same client.
   Three attackers of increasing strength:
   ``weak`` scores ``<g_r, u>`` (gradient alignment with the update, no side information);
   ``calibrated`` removes the population-mean gradient estimated from auxiliary days;
   ``worst_case`` knows every other record of the batch, which is the adversary that the DP
   guarantee is stated against. For the Gaussian mechanism its AUC is bounded by
   ``Phi(1 / (sigma * sqrt(2)))`` (Dong et al., 2022, mu-GDP with mu = 1/sigma); the table
   reports the bound next to the measurement.
2. **Re-identification (linkage)** - link the anonymised updates of one round to the clients
   of the previous round by cosine similarity (chance 1/N). ``structural`` exploits the
   client-id input column of the shared model (only the owner writes to it);
   ``behaviour`` removes the id and group columns and links on the rest.
3. **Attribute inference** - infer the client's socio-economic group from its update
   (``structural``: energy in the group input columns; ``learned``: leave-one-client-out
   nearest centroid on the remaining coordinates). Chance is the majority-class share.

The simulator has no occupancy variable, so occupancy inference is not measured; membership
of a household-day and the socio-economic group are the sensitive facts that exist here.

Outputs: ``results/tables/month7_attacks.csv`` (per checkpoint), ``month7_attacks_summary.csv``
and ``results/figures/month7_attacks.png``.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "envs", REPO_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

from omegaconf import OmegaConf  # noqa: E402

from govgridmarl.evaluation import ci95  # noqa: E402
from govgridmarl.evaluation.stats import auc  # noqa: E402
from govgridmarl.privacy import noise_for_epsilon  # noqa: E402

EPSILONS = (8.0, 3.0, 1.0, 0.5)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def input_columns(net, n_in: int) -> dict[int, np.ndarray]:
    """Flat-parameter indices of every first-layer weight column, keyed by input index."""
    cols: dict[int, list[np.ndarray]] = {j: [] for j in range(n_in)}
    off = 0
    for p in net.parameters():
        k = p.numel()
        if p.ndim == 2 and p.shape[1] == n_in:
            idx = off + np.arange(k).reshape(p.shape)
            for j in range(n_in):
                cols[j].append(idx[:, j])
        off += k
    return {j: np.concatenate(v) for j, v in cols.items() if v}


def cos_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a @ b.T


def attack_checkpoint(agent, env_fn, seed: int, rounds: int, n_envs: int, n_steps: int) -> list:
    """All three attacks against one global model; returns one row per (mechanism, attack)."""
    from govgridmarl.training import Trainer

    N, C = agent.n_agents, agent.dp_clip
    rng = torch.Generator().manual_seed(1234 + seed)
    with tempfile.TemporaryDirectory() as tmp:
        tr = Trainer(
            env_fn,
            agent,
            tmp,
            n_envs=n_envs,
            n_steps=n_steps,
            total_timesteps=1,
            eval_every=0,
            seed=500 + seed,
            tracker=None,
        )
        tr._reset_all()
        batches = [tr.collect() for _ in range(rounds)]
        group_ids = np.asarray(tr.envs[0].group_ids)
        obs_dim = batches[0]["obs"].shape[-1]
    net = agent.nets[0]
    cols = input_columns(net, obs_dim + N)
    id_cols = [cols[obs_dim + j] for j in range(N)]
    n_groups = int(group_ids.max()) + 1
    grp_cols = [cols[obs_dim - n_groups + g] for g in range(n_groups)]
    P = sum(p.numel() for p in net.parameters())
    behaviour = np.ones(P, bool)
    for c in id_cols + grp_cols:
        behaviour[c] = False

    # raw per-household-day gradients and the non-private local update, per round and client
    G = [[None] * N for _ in range(rounds)]
    U_fedavg = np.zeros((rounds, N, P), np.float32)
    for r, b in enumerate(batches):
        for i in range(N):
            d = agent.client_tensors(b, i)
            G[r][i] = agent.episode_grads(agent._episodes(d, b["rollout_shape"])).detach()
            delta, _ = agent.client_update(d, b["rollout_shape"], dp=False)
            U_fedavg[r, i] = (-delta).numpy()
    n = G[0][0].shape[0]

    def clipped(g):
        return g * (C / (g.norm(dim=1, keepdim=True) + 1e-12)).clamp(max=1.0)

    mechanisms = [("fedavg", None, None), ("fedsgd", None, 0.0), ("clip", math.inf, 0.0)]
    mechanisms += [(f"eps={e:g}", e, noise_for_epsilon(e, 1, agent.dp_delta)) for e in EPSILONS]
    rows = []
    for name, eps, sigma in mechanisms:
        use_clip = name not in ("fedavg", "fedsgd")
        U = np.zeros((rounds, N, P), np.float32)  # what the aggregator sees (gradient units)
        mia = {"weak": [], "calibrated": [], "worst_case": []}
        for r in range(rounds):
            for i in range(N):
                gm = clipped(G[r][i]) if use_clip else G[r][i]
                gn = clipped(G[(r + 1) % rounds][i]) if use_clip else G[(r + 1) % rounds][i]
                ga = clipped(G[(r + 2) % rounds][i]) if use_clip else G[(r + 2) % rounds][i]
                z = torch.zeros(P)
                if sigma:
                    z = sigma * C * torch.randn(P, generator=rng)
                if name == "fedavg":
                    u = torch.as_tensor(U_fedavg[r, i])
                    u = u / (u.norm() + 1e-12) * gm.mean(0).norm()  # direction only
                else:
                    u = (gm.sum(0) + z) / n
                U[r, i] = u.numpy()
                mia["weak"].append(auc((gm @ u).numpy(), (gn @ u).numpy()))
                mu = ga.mean(0)  # auxiliary days of the same client (attacker side information)
                mia["calibrated"].append(
                    auc(((gm - mu) @ (u - mu)).numpy(), ((gn - mu) @ (u - mu)).numpy())
                )
                if name != "fedavg":  # leave-one-out adversary: everything but record r is known
                    # same record, two worlds: in the batch (g_r + z) or not (fresh noise z')
                    s_in = (gm * gm).sum(1) + gm @ z
                    z2 = sigma * C * torch.randn(P, generator=rng) if sigma else torch.zeros(P)
                    s_out = gm @ z2
                    mia["worst_case"].append(auc(s_in.numpy(), s_out.numpy()))
        bound = float("nan")
        if sigma is not None:
            bound = _phi(1.0 / (sigma * math.sqrt(2.0))) if sigma > 0 else 1.0
        for k, v in mia.items():
            if v:
                rows.append(
                    {
                        "mechanism": name,
                        "epsilon": eps,
                        "attack": f"membership_{k}",
                        "value": float(np.mean(v)),
                        "chance": 0.5,
                        "bound": bound if k == "worst_case" else float("nan"),
                    }
                )
        # --- linkage across consecutive rounds
        acc = {"structural": [], "full": [], "behaviour": []}
        for r in range(rounds - 1):
            a, b = U[r], U[r + 1]
            energy = np.stack([np.linalg.norm(b[:, c], axis=1) for c in id_cols], axis=1)
            acc["structural"].append(float((energy.argmax(1) == np.arange(N)).mean()))
            acc["full"].append(float((cos_matrix(b, a).argmax(1) == np.arange(N)).mean()))
            acc["behaviour"].append(
                float(
                    (cos_matrix(b[:, behaviour], a[:, behaviour]).argmax(1) == np.arange(N)).mean()
                )
            )
        for k, v in acc.items():
            rows.append(
                {
                    "mechanism": name,
                    "epsilon": eps,
                    "attack": f"linkage_{k}",
                    "value": float(np.mean(v)),
                    "chance": 1.0 / N,
                    "bound": float("nan"),
                }
            )
        # --- socio-economic group inference
        majority = float(np.bincount(group_ids).max() / N)
        energy = np.stack([np.linalg.norm(U[:, :, c], axis=2) for c in grp_cols], axis=2)
        structural = float((energy.argmax(2) == group_ids[None, :]).mean())
        X = U[:, :, behaviour]
        X = X / (np.linalg.norm(X, axis=2, keepdims=True) + 1e-12)
        hits = []
        for i in range(N):  # leave one client out, nearest group centroid (cosine)
            others = np.arange(N) != i
            cents, labels = [], []
            for g in range(n_groups):
                m = others & (group_ids == g)
                if m.any():
                    cents.append(X[:, m].reshape(-1, X.shape[2]).mean(0))
                    labels.append(g)
            pred = np.asarray(labels)[cos_matrix(X[:, i], np.stack(cents)).argmax(1)]
            hits.append((pred == group_ids[i]).mean())
        for k, v in (("structural", structural), ("learned", float(np.mean(hits)))):
            rows.append(
                {
                    "mechanism": name,
                    "epsilon": eps,
                    "attack": f"group_{k}",
                    "value": v,
                    "chance": majority,
                    "bound": float("nan"),
                }
            )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="results/runs_m7/ippo_fed/seed*_fed")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--n-steps", type=int, default=96)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    import train as train_mod
    from govgridmarl.agents import make_agent
    from govgridmarl.agents.ppo_core import PPOFamilyAgent

    out = REPO_ROOT / args.out
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rows = []
    for rd in sorted(REPO_ROOT.glob(args.runs)):
        ck = rd / "checkpoints" / "final.pt"
        if not ck.exists():
            continue
        cfg = OmegaConf.load(rd / "config.yaml")
        env_fn = train_mod.build_env_fn(cfg)
        seed = int(cfg.seed)
        trained = PPOFamilyAgent.from_checkpoint(ck)
        probe = env_fn()
        probe.reset(seed=0)
        acfg = OmegaConf.to_container(cfg.agent, resolve=True)
        acfg.pop("name"), acfg.pop("_target_", None)
        torch.manual_seed(seed)
        fresh = make_agent(
            "ippo_fed",
            probe.observation_space(probe.possible_agents[0]).shape[0],
            probe.state_dim,
            len(probe.possible_agents),
            probe.n_levels,
            cfg=acfg,
        )
        for stage, ag in (("initial", fresh), ("trained", trained)):
            res = attack_checkpoint(ag, env_fn, seed, args.rounds, args.n_envs, args.n_steps)
            for r in res:
                rows.append({"run": rd.name, "seed": seed, "stage": stage, **r})
            print(f"{rd.name} {stage}: done", flush=True)
    if not rows:
        print("no checkpoints found")
        return 1
    df = pd.DataFrame(rows)
    df.to_csv(out / "tables" / "month7_attacks.csv", index=False)
    summ = (
        df.groupby(["stage", "attack", "mechanism"], sort=False)
        .agg(
            mean=("value", "mean"),
            ci95=("value", ci95),
            chance=("chance", "first"),
            bound=("bound", "first"),
            n=("value", "size"),
        )
        .reset_index()
    )
    summ.to_csv(out / "tables" / "month7_attacks_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(summ.round(3).to_string(index=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["fedavg", "fedsgd", "clip"] + [f"eps={e:g}" for e in EPSILONS]
    panels = [
        (
            "Membership inference (AUC)",
            ["membership_weak", "membership_calibrated", "membership_worst_case"],
        ),
        (
            "Re-identification across rounds (accuracy)",
            ["linkage_structural", "linkage_full", "linkage_behaviour"],
        ),
        ("Socio-economic group inference (accuracy)", ["group_structural", "group_learned"]),
    ]
    s = summ[summ.stage == "trained"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (title, attacks) in zip(axes, panels):
        w = 0.8 / len(attacks)
        for k, a in enumerate(attacks):
            d = s[s.attack == a].set_index("mechanism").reindex(order)
            x = np.arange(len(order)) + (k - (len(attacks) - 1) / 2) * w
            ax.bar(x, d["mean"], w, yerr=d["ci95"], label=a.split("_", 1)[1].replace("_", " "))
        ch = float(s[s.attack == attacks[0]]["chance"].iloc[0])
        ax.axhline(ch, color="k", ls="--", lw=1, label="chance")
        if "membership_worst_case" in attacks:
            d = s[s.attack == "membership_worst_case"].set_index("mechanism").reindex(order)
            ax.plot(np.arange(len(order)), d["bound"], "k_", ms=14, label="DP bound (worst case)")
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(order, rotation=30, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "figures" / "month7_attacks.png", dpi=160)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
