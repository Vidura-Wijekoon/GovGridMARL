"""Benchmark on the 33-bus feeder with real London days (December 2026 revision).

For every day of a split it runs, on the same households and the same day:

    none            no control
    rule            the hand-written price / load rule
    rule_mask       the rule behind the comfort shield
    schedule        best fixed timetable found on training homes and days, behind the shield
    oracle_peak     perfect foresight, minimise the peak (comfort limits only)
    oracle_grid     perfect foresight, first avoid under-voltage, then minimise the peak
    <learner>       every trained policy found under --runs (label = run tag)

and writes one row per (method, day[, seed]) to ``results/tables/feeder_benchmark_<split>.csv``
plus a summary. ``bound_peak`` is the solver's proof that no comfort-safe controller can cut
the peak of that day by more.

    python experiments/feeder_benchmark.py --split val --days 20
    python experiments/feeder_benchmark.py --split val --runs results/runs_feeder

The test split is locked: it needs ``--final`` and is meant to be run once.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "envs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

from omegaconf import OmegaConf  # noqa: E402


def make_env(split: str, overrides: dict | None = None, env_name: str = "feeder33"):
    from govgrid_envs import GridMARLEnv
    from govgridmarl.data import load_dataset

    e = OmegaConf.to_container(OmegaConf.load(REPO / "configs" / "env" / f"{env_name}.yaml"))
    e.pop("_target_", None)
    e.pop("name", None)
    e.update(overrides or {})
    data = e.pop("data")
    data["split"] = split
    extra = {
        k: data[k]
        for k in ("split", "cluster_size", "flex_shares", "day_kind", "days_of")
        if data.get(k) is not None
    }
    ds = load_dataset(
        data["source"],
        int(e["n_households"]),
        int(e["horizon"]),
        int(data["population"] or 0),
        data.get("path"),
        **extra,
    )
    rw = {"peak": 1.0, "cost": 0.5, "comfort": 0.1, "fairness": 0.0, "safety": 0.0}
    return GridMARLEnv(seed=0, reward_weights=rw, dataset=ds, **e)


def row(ep: dict, horizon: int) -> dict:
    vb = ep["violations_by_constraint"]
    return {
        "date": ep.get("date", ""),
        "peak_reduction_pct": ep["peak_reduction_pct"],
        "base_peak_mw": ep["base_peak_mw"],
        "undervoltage_steps": vb["voltage"],
        "overload_steps": vb["loading"],
        "comfort_steps": vb["comfort"],
        "violation_rate": ep["violation_rate"],
        "vm_min": ep["vm_min_day"],
        "jain_frac": ep["jain_frac"],
        "jain_kwh": ep["jain_index"],
        "vulnerable_burden_ratio": ep["vulnerable_burden_ratio"],
        "energy_shed_pct": 100 * (1 - ep["energy_res_mwh"] / ep["energy_base_mwh"]),
    }


def play(env, agent, day: int, use_mask: bool) -> dict:
    agents = env.possible_agents
    obs, _ = env.reset(seed=day, options={"day": day})
    info = {}
    while env.agents:
        o = np.stack([obs[a] for a in agents])
        a, _, _ = agent.act(
            o, env.state(), deterministic=True, mask=env.action_mask() if use_mask else None
        )
        obs, _, _, _, info = env.step({ag: int(a[i]) for i, ag in enumerate(agents)})
    return info[agents[0]]["episode"]


def main() -> int:
    from govgridmarl.agents.heuristic import NoControl, RuleBasedDR
    from govgridmarl.baselines import (
        env_day_inputs,
        fixed_schedule,
        optimal_plan,
        run_plan,
        voltage_sensitivity,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--final", action="store_true", help="required to open the locked test split")
    ap.add_argument("--days", type=int, default=0, help="first N days of the split (0 = all)")
    ap.add_argument("--stride", type=int, default=1, help="use every k-th day of the split")
    ap.add_argument("--runs", default=None, help="run root with trained policies (optional)")
    ap.add_argument("--checkpoint", default="final.pt", help="checkpoint file name in each run")
    ap.add_argument("--env", default="feeder33")
    ap.add_argument("--set", nargs="*", default=[], help="env overrides key=value")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--time-limit", type=float, default=60.0)
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        ap.error("the test split is locked; pass --final for the one final evaluation")
    ov = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        ov[k] = __import__("yaml").safe_load(v)
    env = make_env(args.split, ov, args.env)
    labels = env.dataset.day_labels
    n_days = len(labels) if args.days <= 0 else min(args.days, len(labels))
    T = env.horizon
    kw = dict(
        n_levels=env.n_levels,
        max_curtail=env.max_curtail,
        rebound=env.rebound,
        rebound_steps=env.rebound_steps,
    )
    print(
        f"{env.dataset.source}\n{n_days} days, {env.n_households} agents, "
        f"{int(env.homes.sum())} homes, residential peak {env.residential_mw} MW",
        flush=True,
    )

    # fixed timetable: optimised on *training* homes and days, applied to this split
    sched = None
    if not args.no_oracle:
        tr = make_env("train", ov, args.env)
        pick = np.linspace(0, len(tr.dataset.day_labels) - 1, 12).astype(int)
        sched = fixed_schedule(
            [env_day_inputs(tr, day=int(d)) for d in pick],
            tr.homes,
            tr.comfort_tol,
            time_limit=2 * args.time_limit,
            **kw,
        )
        print(
            f"fixed schedule on 12 training days: {sched.peak_reduction_pct:.2f} % ({sched.status})",
            flush=True,
        )

    policies: dict[str, object] = {}
    if args.runs:
        from govgridmarl.agents.ppo_core import PPOFamilyAgent

        for ck in sorted((REPO / args.runs).glob(f"*/seed*/checkpoints/{args.checkpoint}")):
            m = re.match(r"seed(\d+)(?:_(.+))?$", ck.parents[1].name)
            label = f"{ck.parents[2].name}{'_' + m.group(2) if m.group(2) else ''}"
            policies[f"{label}|{m.group(1)}"] = PPOFamilyAgent.from_checkpoint(ck)

    rows = []
    for d in range(0, n_days, max(1, args.stride)):

        def add(method, ep, seed=-1, **extra):
            rows.append(
                {"method": method, "seed": seed, "day": d, **row(ep, T), **extra, "date": labels[d]}
            )

        add("none", play(env, NoControl(), d, False))
        add("rule", play(env, RuleBasedDR(n_levels=env.n_levels), d, False))
        add("rule_mask", play(env, RuleBasedDR(n_levels=env.n_levels), d, True))
        if sched is not None:
            add("schedule", run_plan(env, sched.actions, day=d, seed=d))
            base, flex = env_day_inputs(env, day=d)
            p = optimal_plan(
                base, flex, env.homes, env.comfort_tol, time_limit=args.time_limit, **kw
            )
            add(
                "oracle_peak",
                run_plan(env, p.actions, day=d, seed=d),
                bound_peak=p.bound_peak_reduction_pct,
            )
            volt = voltage_sensitivity(env, base)
            volt["margin"] = 0.001
            g = optimal_plan(
                base, flex, env.homes, env.comfort_tol, volt=volt, time_limit=args.time_limit, **kw
            )
            add(
                "oracle_grid",
                run_plan(env, g.actions, day=d, seed=d),
                planned_violations=g.violation_steps,
            )
        for key, agent in policies.items():
            label, seed = key.split("|")
            masked = bool(agent.cfg.extra.get("action_mask", False))
            add(label, play(env, agent, d, masked), int(seed))
        last = {r["method"]: r for r in rows if r["day"] == d}
        print(
            f"day {d:2d} {labels[d]} | "
            + " | ".join(
                f"{m} {r['peak_reduction_pct']:.1f}%/{r['undervoltage_steps']}uv"
                for m, r in last.items()
            ),
            flush=True,
        )

    df = pd.DataFrame(rows)
    out = REPO / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    df.to_csv(out / f"feeder_benchmark_{args.split}{tag}.csv", index=False)
    num = [
        "peak_reduction_pct",
        "undervoltage_steps",
        "comfort_steps",
        "vm_min",
        "jain_frac",
        "energy_shed_pct",
    ] + (["bound_peak"] if "bound_peak" in df else [])
    per_seed = df.groupby(["method", "seed"])[num].mean()
    summ = per_seed.groupby("method").agg(["mean", "std", "count"])
    days_clean = df.assign(clean=df.undervoltage_steps == 0).groupby("method").clean.mean()
    flat = per_seed.groupby("method").mean()
    flat["days_without_undervoltage_pct"] = 100 * days_clean
    flat["seeds"] = per_seed.groupby("method").size()
    flat.to_csv(out / f"feeder_benchmark_{args.split}{tag}_summary.csv")
    print(flat.round(3).to_string())
    _ = summ
    return 0


if __name__ == "__main__":
    sys.exit(main())
