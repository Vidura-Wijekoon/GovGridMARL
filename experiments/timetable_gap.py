"""Why does the fixed timetable beat the learners? Diagnostics that need no training.

For every validation day the fixed timetable, optionally the perfect-foresight optimum, and
every trained policy are replayed in an environment that carries the *training* reward of the
December learners (peak 1.0, cost 0.5, comfort 0.1, fairness 2.0, quadratic peak term). For each
controller and day it records

    peak cut (the metric), and the return under the training reward with its four parts
    how much energy is curtailed, and how much of it inside the peak window
    how much load the rebound puts back into the peak window
    the mean curtailment level per half-hour (second table, for the timing picture)

If the learners collect *more* training reward than the timetable while cutting the peak less,
they are not failing to learn: they are optimising something else than the daily peak.

    python experiments/timetable_gap.py --runs results/runs_feeder results/runs_gap

Writes results/tables/timetable_gap_returns.csv, timetable_gap_summary.csv and
timetable_gap_profile.csv. Validation split only; the test split is never touched.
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
for p in (REPO / "src", REPO / "envs", REPO / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

from feeder_benchmark import make_env  # noqa: E402

TRAIN_WEIGHTS = {"peak": 1.0, "cost": 0.5, "comfort": 0.1, "fairness": 2.0, "safety": 0.0}
PEAK_WINDOW = 0.90  # half-hours whose uncontrolled load is at least 90 % of the day's peak


def episode(env, day: int, choose) -> dict:
    """Replay one validation day; ``choose(obs_matrix, t, mask)`` returns the (N,) levels."""
    agents = env.possible_agents
    obs, _ = env.reset(seed=day, options={"day": day})
    w = env.w
    pr = env._p_ref_home
    homes_kw = float(env.homes.sum()) / 1000.0  # MW per (kW per home)
    tot = fair = comf = proxy = 0.0
    levels, res, base = [], [], []
    info = {}
    while env.agents:
        t = env._t
        a = np.asarray(choose(np.stack([obs[k] for k in agents]), t, env.action_mask()), dtype=int)
        obs, _, _, _, info = env.step({ag: int(a[i]) for i, ag in enumerate(agents)})
        first = info[agents[0]]
        tot += first["team_reward"]
        fair += w["fairness"] * float(np.mean([info[k]["objectives"]["fairness"] for k in agents]))
        comf += w["comfort"] * float(np.mean([info[k]["objectives"]["comfort"] for k in agents]))
        p, pb = first["p_res_mw"] / homes_kw, first["p_base_mw"] / homes_kw
        proxy += w["peak"] * ((pb / pr) ** 2 - (p / pr) ** 2)
        levels.append(a)
        res.append(first["p_res_mw"])
        base.append(first["p_base_mw"])
    ep = info[agents[0]]["episode"]
    res, base = np.asarray(res), np.asarray(base)
    window = base >= PEAK_WINDOW * base.max()
    cut = np.maximum(base - res, 0.0)  # net fall of the load per half-hour (MW)
    back = np.maximum(res - base, 0.0)  # net rise (rebound) per half-hour
    lv = np.asarray(levels)  # (T, N)
    return {
        "date": ep.get("date", ""),
        "peak_reduction_pct": ep["peak_reduction_pct"],
        "return_total": tot,
        "return_peak_proxy": proxy,
        "return_cost": tot - fair - comf - proxy,
        "return_comfort": comf,
        "return_fairness": fair,
        "energy_shed_pct": 100 * (1 - ep["energy_res_mwh"] / ep["energy_base_mwh"]),
        "window_halfhours": int(window.sum()),
        "cut_in_window_pct": 100 * cut[window].sum() / max(cut.sum(), 1e-12),
        "cut_in_window_mwh": 0.5 * cut[window].sum(),
        "cut_total_mwh": 0.5 * cut.sum(),
        "rebound_in_window_mwh": 0.5 * back[window].sum(),
        "new_peak_outside_window": int(not window[int(res.argmax())]),
        "active_halfhours": int((lv.max(axis=1) > 0).sum()),
        "agents_active_at_peak_pct": 100 * float((lv[int(base.argmax())] > 0).mean()),
        "jain_frac": ep["jain_frac"],
        "_levels": lv.mean(axis=1),
        "_res": res,
        "_base": base,
    }


def main() -> int:
    from govgridmarl.baselines import env_day_inputs, fixed_schedule, optimal_plan

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="*", default=["results/runs_feeder"])
    ap.add_argument("--days", type=int, default=0, help="first N validation days (0 = all)")
    ap.add_argument("--oracle-days", type=int, default=0, help="also solve the optimum on N days")
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--checkpoint", default="final.pt", help="checkpoint file name in each run")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    env = make_env("val")
    env.w = dict(TRAIN_WEIGHTS)
    labels = env.dataset.day_labels
    n_days = len(labels) if args.days <= 0 else min(args.days, len(labels))
    kw = dict(
        n_levels=env.n_levels,
        max_curtail=env.max_curtail,
        rebound=env.rebound,
        rebound_steps=env.rebound_steps,
    )
    print(
        f"{env.dataset.source}\n{n_days} validation days, training reward {TRAIN_WEIGHTS}",
        flush=True,
    )

    tr = make_env("train")
    pick = np.linspace(0, len(tr.dataset.day_labels) - 1, 12).astype(int)
    sched = fixed_schedule(
        [env_day_inputs(tr, day=int(d)) for d in pick],
        tr.homes,
        tr.comfort_tol,
        time_limit=2 * args.time_limit,
        **kw,
    )
    print(f"fixed timetable on 12 training days: {sched.peak_reduction_pct:.2f} %", flush=True)

    def shield(a, mask):  # highest allowed level not above the requested one
        lv = np.arange(mask.shape[1])
        return np.where(mask & (lv[None, :] <= a[:, None]), lv[None, :], 0).max(axis=1)

    def table(actions):
        return lambda obs, t, mask: shield(np.asarray(actions[:, t], dtype=int), mask)

    policies: dict[str, object] = {}
    from govgridmarl.agents.ppo_core import PPOFamilyAgent

    for root in args.runs:
        for ck in sorted((REPO / root).glob(f"*/seed*/checkpoints/{args.checkpoint}")):
            m = re.match(r"seed(\d+)(?:_(.+))?$", ck.parents[1].name)
            label = f"{ck.parents[2].name}{'_' + m.group(2) if m.group(2) else ''}"
            policies[f"{label}|{m.group(1)}"] = PPOFamilyAgent.from_checkpoint(ck)
    print(f"{len(policies)} policies", flush=True)

    def learned(agent):
        masked = bool(agent.cfg.extra.get("action_mask", False))

        def choose(obs, t, mask):
            a, _, _ = agent.act(obs, env.state(), deterministic=True, mask=mask if masked else None)
            return a

        return choose

    rows, prof = [], []

    def add(method, seed, d, r):
        for slot, (lv, rs, bs) in enumerate(zip(r.pop("_levels"), r.pop("_res"), r.pop("_base"))):
            prof.append(
                {
                    "method": method,
                    "seed": seed,
                    "day": d,
                    "slot": slot,
                    "level": lv,
                    "res_mw": rs,
                    "base_mw": bs,
                }
            )
        rows.append({"method": method, "seed": seed, "day": d, **r})

    for d in range(n_days):
        add("none", -1, d, episode(env, d, lambda obs, t, mask: np.zeros(len(obs), dtype=int)))
        add("schedule", -1, d, episode(env, d, table(sched.actions)))
        if d < args.oracle_days:
            base, flex = env_day_inputs(env, day=d)
            plan = optimal_plan(
                base, flex, env.homes, env.comfort_tol, time_limit=args.time_limit, **kw
            )
            add("oracle_peak", -1, d, episode(env, d, table(plan.actions)))
        for key, agent in policies.items():
            label, seed = key.split("|")
            add(label, int(seed), d, episode(env, d, learned(agent)))
        last = {r["method"]: r for r in rows if r["day"] == d}
        print(
            f"day {d:2d} {labels[d]} | "
            + " | ".join(
                f"{m} {r['peak_reduction_pct']:.1f}%/R{r['return_total']:.2f}"
                for m, r in last.items()
            ),
            flush=True,
        )

    df = pd.DataFrame(rows)
    out = REPO / "results" / "tables"
    tag = f"_{args.tag}" if args.tag else ""
    df.to_csv(out / f"timetable_gap_returns{tag}.csv", index=False)
    num = [c for c in df.columns if c not in ("method", "seed", "day", "date")]
    summ = df.groupby(["method", "seed"])[num].mean().groupby("method").mean()
    summ["seeds"] = df.groupby("method").seed.nunique()
    summ = summ.sort_values("peak_reduction_pct", ascending=False)
    summ.to_csv(out / f"timetable_gap_summary{tag}.csv")
    pf = (
        pd.DataFrame(prof)
        .groupby(["method", "slot"])[["level", "res_mw", "base_mw"]]
        .mean()
        .reset_index()
    )
    pf.to_csv(out / f"timetable_gap_profile{tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summ.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
