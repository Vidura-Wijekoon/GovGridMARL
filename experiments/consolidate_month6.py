"""Month-6 consolidation: robustness, sensitivity and the Phase-2 results pack (m6-t3 .. m6-t6).

Every run directory under ``--run-roots`` (default ``results/runs_m6`` and
``results/runs_m6_118``) carries the Hydra config it was trained with; the evaluator
rebuilds that exact environment (population, data source, reward, fairness form, case) and
scores the final checkpoint, deterministic policy, on:

==================  ==========================================================================
scenario            definition
==================  ==========================================================================
nominal             20 protocol days (seeds 10000-10019, day_scale 1.0) on the training population
heatwave            demand x 1.3 and background x 1.25 (the proposal's "heatwave surge")
comm_failure_30/60  each agent loses the DSO/aggregator broadcast (price, PV, voltage, loading,
                    aggregate load) with probability 0.3 / 0.6 per hour and acts on the last
                    value it received (the proposal's "communication failures")
n1_line<k>          one line out of service (three binding, relievable outages), 10 days
transfer_pop0       a population never seen in training (synthetic population 0), 20 days
comfort x s         comfort tolerances scaled by s in {0.8, 0.9, 1.1, 1.2}         (m6-t5)
rating x r          thermal ratings at r in {1.3, 1.4, 1.6} x nominal flow          (m6-t5)
==================  ==========================================================================

Outputs (``results/tables``): ``month6_per_run.csv`` (run x scenario), ``month6_summary.csv``
(mean and 95 % CI per configuration x scenario), ``month6_targets.csv`` (gate check per
configuration on the nominal days), ``phase1_five_seed.csv`` (m3-t9), and figures
``month6_benchmark.png``, ``month6_robustness.png``, ``month6_sensitivity.png``,
``month6_training_curves.png``.

Stress scenarios run only for IEEE-14 configurations; IEEE-118 runs get nominal + heatwave.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT / "envs", REPO_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

from omegaconf import OmegaConf  # noqa: E402

from govgridmarl.evaluation import check_targets, ci95  # noqa: E402

PUBLIC_IDX = [5, 6, 7, 8, 9, 10]  # price now/next, PV, bus voltage, max loading, aggregate load
KPIS = [
    "return",
    "peak_reduction_pct",
    "cost_total",
    "jain_index",
    "jain_frac",
    "violation_rate",
    "viol_voltage",
    "viol_loading",
    "viol_comfort",
    "loading_max",
    "group_gap_ratio",
    "vulnerable_burden_ratio",
]
NICE = {
    "eff_p42": "MAPPO, efficiency only (Phase 1)",
    "unc_p42": "MAPPO, fairness shaping",
    "joint_p42": "joint Lagrangian (safety + fairness)",
    "mask_p42": "MAPPO + comfort mask",
    "jointmask_p42": "joint Lagrangian + mask",
}
_ENV_CACHE: dict = {}


def env_for(cfg, **over):
    """Environment of a run config with scenario overrides (cached)."""
    import train as train_mod

    key = (
        OmegaConf.to_yaml(cfg.env),
        OmegaConf.to_yaml(cfg.reward),
        int(cfg.seed),
        tuple(sorted(over.items())),
    )
    if key not in _ENV_CACHE:
        c = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        for k, v in over.items():
            if k == "population":
                c.env.data.source = "synthetic"
                c.env.data.population = v
            else:
                c.env[k] = v
        _ENV_CACHE[key] = train_mod.build_env_fn(c)()
    return _ENV_CACHE[key]


def rollout(env, agent, seed, day_scale=1.0, use_mask=False, drop_p=0.0, rng=None):
    agents = env.possible_agents
    obs, _ = env.reset(seed=seed, options={"day_scale": day_scale})
    team, lmax = 0.0, 0.0
    last = None
    while env.agents:
        o = np.stack([obs[a] for a in agents])
        if drop_p > 0:
            if last is None:
                last = o[:, PUBLIC_IDX].copy()
            lost = rng.random(len(agents)) < drop_p
            o[lost][:, PUBLIC_IDX] = 0  # no-op (kept for clarity); stale values applied below
            pub = o[:, PUBLIC_IDX]
            pub[lost] = last[lost]
            o[:, PUBLIC_IDX] = pub
            last = pub.copy()
        mask = env.action_mask() if use_mask else None
        a, _, _ = agent.act(o, env.state(), deterministic=True, mask=mask)
        obs, _, _, _, info = env.step({ag: int(a[i]) for i, ag in enumerate(agents)})
        i0 = info[agents[0]]
        team += i0["team_reward"]
        lmax = max(lmax, i0["loading_max"])
    ep = i0["episode"]
    vb = ep["violations_by_constraint"]
    return {
        "return": team,
        "peak_reduction_pct": ep["peak_reduction_pct"],
        "cost_total": ep["cost_total"],
        "jain_index": ep["jain_index"],
        "jain_frac": ep["jain_frac"],
        "violation_rate": ep["violation_rate"],
        "viol_voltage": vb["voltage"] / env.horizon,
        "viol_loading": vb["loading"] / env.horizon,
        "viol_comfort": vb["comfort"] / env.horizon,
        "loading_max": lmax,
        "group_gap_ratio": ep["group_gap_ratio"],
        "vulnerable_burden_ratio": ep["vulnerable_burden_ratio"],
    }


def screen_n1(cfg, n_top=3):
    env = env_for(cfg)
    rows = []
    for k in range(env._pf.n_lines):
        env.set_contingency(k)
        lm, conv = [], True
        env.reset(seed=10_000, options={"day_scale": 1.0})
        while env.agents:
            _, _, _, _, info = env.step({a: 0 for a in env.agents})
            i0 = info[env.possible_agents[0]]
            lm.append(i0["loading_max"])
            conv &= bool(i0["pf_converged"])
        rows.append((k, conv, max(lm)))
    env.set_contingency(None)
    ok = sorted([(m, k) for k, c, m in rows if c and 1.0 < m <= 2.0], reverse=True)
    return [k for _, k in ok[:n_top]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-roots", nargs="+", default=["results/runs_m6", "results/runs_m6_118"])
    ap.add_argument("--n-days", type=int, default=20)
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="nominal scenario only")
    args = ap.parse_args()
    out = REPO_ROOT / args.out
    fig_dir, tab_dir = out / "figures", out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    from govgridmarl.agents.heuristic import NoControl, RuleBasedDR
    from govgridmarl.agents.ppo_core import PPOFamilyAgent

    runs = []
    for root in args.run_roots:
        for ck in sorted((REPO_ROOT / root).glob("*/seed*/checkpoints/final.pt")):
            rd = ck.parents[1]
            m = re.match(r"seed(\d+)_(.+)$", rd.name)
            if not m or not (rd / "config.yaml").exists():
                continue
            cfg = OmegaConf.load(rd / "config.yaml")
            agent = PPOFamilyAgent.from_checkpoint(ck)
            runs.append(
                {
                    "label": m.group(2),
                    "learner": ck.parents[2].name,
                    "seed": int(m.group(1)),
                    "cfg": cfg,
                    "agent": agent,
                    "mask": bool(agent.cfg.extra.get("action_mask", False)),
                    "dir": rd,
                    "case": str(cfg.env.case),
                }
            )
    print(f"{len(runs)} runs: {sorted({(r['learner'], r['label']) for r in runs})}")
    if not runs:
        return 1
    days = [10_000 + k for k in range(args.n_days)]
    ref = next((r for r in runs if r["case"] == "ieee14" and r["label"].endswith("p42")), None)
    n1 = screen_n1(ref["cfg"]) if (ref and not args.quick) else []
    print("N-1 lines:", n1)

    rows = []

    def score(
        r, scen, env, dlist, ds=1.0, drop=0.0, agent=None, mask=None, label=None, learner=None
    ):
        rng = np.random.default_rng(1234 + r["seed"])
        ag = agent if agent is not None else r["agent"]
        um = r["mask"] if mask is None else mask
        res = [rollout(env, ag, d, ds, um, drop, rng) for d in dlist]
        row = {
            "label": label or r["label"],
            "learner": learner or r["learner"],
            "seed": r["seed"],
            "case": r["case"],
            "scenario": scen,
        }
        row.update({k: float(np.mean([x[k] for x in res])) for k in KPIS})
        rows.append(row)
        return row

    for r in runs:
        cfg = r["cfg"]
        row = score(r, "nominal", env_for(cfg), days)
        print(
            f"  {r['learner']:17s} {r['label']:16s} s{r['seed']} | peak {row['peak_reduction_pct']:5.1f}% | Jf {row['jain_frac']:.3f} "
            f"| viol {row['violation_rate']:.3f} (C {row['viol_comfort']:.3f} L {row['viol_loading']:.3f})"
        )
        if args.quick:
            continue
        score(r, "heatwave", env_for(cfg, background_factor=1.25), days, ds=1.3)
        if r["case"] != "ieee14":
            continue
        for pdrop in (0.3, 0.6):
            score(r, f"comm_failure_{int(pdrop * 100)}", env_for(cfg), days, drop=pdrop)
        if r["label"].endswith("p42"):
            for k in n1:
                score(r, f"n1_line{k}", env_for(cfg, contingency=k), days[:10])
            score(r, "transfer_pop0", env_for(cfg, population=0), days)
            if (
                r["label"] in ("joint_p42", "unc_p42", "mask_p42", "eff_p42")
                and r["learner"] != "ppo"
            ):
                for sc in (0.8, 0.9, 1.1, 1.2):
                    score(r, f"comfort_x{sc}", env_for(cfg, comfort_scale=sc), days[:10])
                for rf in (1.3, 1.4, 1.6):
                    score(r, f"rating_x{rf}", env_for(cfg, rating_factor=rf), days[:10])

    # fixed policies on the reference population (+ the mask as a wrapper for the rule)
    if ref is not None:
        for name, pol, um in (
            ("none", NoControl(), False),
            ("heuristic", RuleBasedDR(), False),
            ("heuristic+mask", RuleBasedDR(), True),
        ):
            fake = dict(ref, seed=0)
            scen_list = [("nominal", {}, days, 1.0, 0.0)]
            if not args.quick:
                scen_list += [
                    ("heatwave", {"background_factor": 1.25}, days, 1.3, 0.0),
                    ("comm_failure_30", {}, days, 1.0, 0.3),
                ]
                scen_list += [(f"n1_line{k}", {"contingency": k}, days[:10], 1.0, 0.0) for k in n1]
            for scen, over, dl, ds, dp in scen_list:
                score(
                    fake,
                    scen,
                    env_for(ref["cfg"], **over),
                    dl,
                    ds=ds,
                    drop=dp,
                    agent=pol,
                    mask=um,
                    label=name,
                    learner="fixed",
                )

    per = pd.DataFrame(rows)
    per.to_csv(tab_dir / "month6_per_run.csv", index=False)
    g = per.groupby(["case", "learner", "label", "scenario"])
    summ = (
        g[KPIS]
        .mean()
        .add_suffix("_mean")
        .join(g[KPIS].agg(ci95).add_suffix("_ci95"))
        .join(g.size().rename("n_seeds"))
        .reset_index()
    )
    summ.to_csv(tab_dir / "month6_summary.csv", index=False)

    nom = per[per.scenario == "nominal"]
    tg = []
    for (case, learner, label), d in nom.groupby(["case", "learner", "label"]):
        chk = check_targets(
            {
                "peak_reduction_pct": d.peak_reduction_pct.mean(),
                "jain_index": d.jain_frac.mean(),
                "violation_rate": d.violation_rate.mean(),
            }
        )
        sp = sum(
            check_targets(
                {
                    "peak_reduction_pct": x.peak_reduction_pct,
                    "jain_index": x.jain_frac,
                    "violation_rate": x.violation_rate,
                }
            ).passed
            for _, x in d.iterrows()
        )
        tg.append(
            {
                "case": case,
                "learner": learner,
                "label": label,
                "n": len(d),
                "peak_reduction_pct": d.peak_reduction_pct.mean(),
                "peak_ci95": ci95(d.peak_reduction_pct),
                "jain_frac": d.jain_frac.mean(),
                "jain_kwh": d.jain_index.mean(),
                "violation_rate": d.violation_rate.mean(),
                "viol_comfort": d.viol_comfort.mean(),
                "viol_loading": d.viol_loading.mean(),
                "cost_total": d.cost_total.mean(),
                "vulnerable_burden_ratio": d.vulnerable_burden_ratio.mean(),
                "all_targets": chk.passed,
                "seeds_passing": f"{sp}/{len(d)}",
            }
        )
    targets = pd.DataFrame(tg).sort_values(["case", "label", "learner"])
    targets.to_csv(tab_dir / "month6_targets.csv", index=False)
    print(targets.round(3).to_string(index=False))
    p1 = targets[targets.label.isin(["eff_p42", "none", "heuristic"])]
    p1.to_csv(tab_dir / "phase1_five_seed.csv", index=False)

    # ---------------------------------------------------------------- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e5e1",
            "grid.linewidth": 0.6,
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "legend.frameon": False,
        }
    )
    pal = ["#8a8985", "#eda100", "#2a78d6", "#eb6834", "#1baf7a", "#d63a6e", "#8a5cd6", "#52514e"]
    main_labels = [
        x
        for x in [
            "none",
            "heuristic",
            "heuristic+mask",
            "eff_p42",
            "unc_p42",
            "joint_p42",
            "mask_p42",
            "jointmask_p42",
        ]
        if x in set(targets.label)
    ]
    t14 = (
        targets[
            (targets.case == "ieee14")
            & targets.label.isin(main_labels)
            & (targets.learner.isin(["fixed", "mappo", "mappo_lagrangian"]))
        ]
        .set_index("label")
        .reindex(main_labels)
    )
    if len(t14):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
        for ax, col, lab, line in zip(
            axes,
            ["peak_reduction_pct", "jain_frac", "violation_rate"],
            ["peak reduction (%)", "Jain (relative burden)", "violation rate"],
            [15, 0.85, None],
        ):
            ax.bar(
                range(len(t14)),
                t14[col],
                color=pal[: len(t14)],
                width=0.65,
                yerr=t14["peak_ci95"] if col == "peak_reduction_pct" else None,
                capsize=2,
            )
            for i, v in enumerate(t14[col]):
                ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
            if line:
                ax.axhline(line, color="#52514e", lw=0.8, ls=":")
            ax.set_xticks(range(len(t14)))
            ax.set_xticklabels(
                [NICE.get(x, x).replace(" (", "\\n(").replace(", ", ",\\n") for x in t14.index],
                fontsize=6.5,
                rotation=20,
            )
            ax.set_title(lab, loc="left")
            ax.grid(axis="x", visible=False)
        fig.suptitle(
            "Month-6 confirmation on IEEE-14, population 42 (20 protocol days; mean over seeds, 95 % CI on peak)",
            x=0.02,
            ha="left",
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "month6_benchmark.png")
        plt.close(fig)

    if not args.quick:
        rob_sc = (
            ["nominal", "heatwave", "comm_failure_30", "comm_failure_60"]
            + [f"n1_line{k}" for k in n1]
            + ["transfer_pop0"]
        )
        labs = [
            x
            for x in ["heuristic", "unc_p42", "joint_p42", "mask_p42", "jointmask_p42"]
            if x in set(per.label)
        ]
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
        w = 0.8 / max(1, len(labs))
        for j, lb in enumerate(labs):
            d = (
                per[(per.label == lb) & (per.learner != "ppo")]
                .groupby("scenario")[["viol_comfort", "peak_reduction_pct"]]
                .mean()
                .reindex(rob_sc)
            )
            x = np.arange(len(rob_sc)) + (j - len(labs) / 2 + 0.5) * w
            axes[0].bar(x, d.viol_comfort, w, color=pal[j + 1], label=NICE.get(lb, lb))
            axes[1].bar(x, d.peak_reduction_pct, w, color=pal[j + 1])
        for ax, yl in zip(axes, ["comfort-violating hours (share)", "peak reduction (%)"]):
            ax.set_xticks(range(len(rob_sc)))
            ax.set_xticklabels([s.replace("_", "\\n") for s in rob_sc], fontsize=7)
            ax.set_ylabel(yl)
            ax.grid(axis="x", visible=False)
        axes[1].axhline(15, color="#52514e", lw=0.8, ls=":")
        axes[0].legend(fontsize=7)
        fig.suptitle(
            "Robustness: heat wave, communication failures, N-1 outages, unseen households",
            x=0.02,
            ha="left",
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "month6_robustness.png")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
        for j, lb in enumerate(
            [x for x in ["unc_p42", "joint_p42", "mask_p42"] if x in set(per.label)]
        ):
            d = per[(per.label == lb) & (per.learner != "ppo")]
            xs, ys, ps = [], [], []
            for sc in (0.8, 0.9, 1.0, 1.1, 1.2):
                dd = d[d.scenario == ("nominal" if sc == 1.0 else f"comfort_x{sc}")]
                if len(dd):
                    xs.append(sc)
                    ys.append(dd.viol_comfort.mean())
                    ps.append(dd.peak_reduction_pct.mean())
            axes[0].plot(xs, ys, "o-", color=pal[j + 2], label=NICE.get(lb, lb))
            axes[1].plot(xs, ps, "o-", color=pal[j + 2])
        axes[0].set_xlabel("comfort tolerance scale")
        axes[1].set_xlabel("comfort tolerance scale")
        axes[0].set_ylabel("comfort-violating hours (share)")
        axes[1].set_ylabel("peak reduction (%)")
        axes[0].legend(fontsize=7)
        fig.suptitle(
            "Threshold sensitivity (policies trained at scale 1.0, evaluated at other thresholds)",
            x=0.02,
            ha="left",
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "month6_sensitivity.png")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    seen = {}
    for r in runs:
        if (
            r["case"] != "ieee14"
            or not r["label"].endswith("p42")
            or r["learner"] == "ppo"
            or r["learner"] == "ippo"
        ):
            continue
        seen.setdefault(r["label"], []).append(pd.read_csv(r["dir"] / "metrics.csv"))
    for j, (lb, dfs) in enumerate(sorted(seen.items())):
        d = pd.concat(dfs).groupby("timesteps")
        for ax, col in zip(axes, ["peak_reduction_pct", "violation_rate", "jain_frac"]):
            mu = d[col].mean().rolling(9, min_periods=1, center=True).mean()
            ax.plot(mu.index, mu, color=pal[(j + 2) % len(pal)], lw=1.6, label=NICE.get(lb, lb))
    for ax, yl in zip(
        axes, ["peak reduction (%)", "training violation rate", "Jain (relative burden)"]
    ):
        ax.set_ylabel(yl)
        ax.set_xlabel("environment steps")
    axes[0].axhline(15, color="#52514e", lw=0.8, ls=":")
    axes[1].legend(fontsize=7)
    fig.suptitle("Training curves, IEEE-14 population 42 (mean over seeds)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "month6_training_curves.png")
    plt.close(fig)
    print("wrote tables + figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
