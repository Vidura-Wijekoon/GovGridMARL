"""Record real days on the 33-bus feeder, half-hour by half-hour, for the grid replay page.

For a sample of validation days it runs every controller on the same homes and the same day
and stores, for each half-hour: the residential load, every bus voltage (AC power flow), the
highest line loading and the curtailment level of each of the 32 agents.

    none          no control
    rule          hand-written rule behind the comfort shield
    schedule      fixed timetable built on training homes and days, behind the shield
    oracle_peak   perfect foresight, minimise the peak
    oracle_grid   perfect foresight, voltage first, then the peak
    <learner>     one trained policy per method (seed 0 unless --seed says otherwise)

    python experiments/grid_replay.py --set london --stride 3
    python experiments/grid_replay.py --set australia --stride 8
    python scripts/grid_replay_page.py            # writes results/grid_replay.html

Output: ``results/grid_replay/<set>.json``. Validation homes only; the test split is not used.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "envs", REPO / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

from feeder_benchmark import make_env  # noqa: E402

SETS = {
    "london": {
        "title": "London, validation weekdays",
        "note": "Low Carbon London homes never used in training, November and December 2013",
        "overrides": {},
    },
    "australia": {
        "title": "Australia, validation weekdays",
        "note": "62 Ausgrid homes (New South Wales); the learners were trained on London homes only",
        "overrides": {
            "data": {
                "source": "ausgrid",
                "path": None,
                "population": 0,
                "split": "val",
                "cluster_size": 15,
                "flex_shares": None,
            }
        },
    },
}

# key -> (label, kind, run folder under results/, with {seed})
LEARNERS = {
    "ippo": ("Independent learners (IPPO)", "runs_dec/ippo/seed{seed}_runmax"),
    "mappo_sep": ("Shared critic, one network per agent", "runs_dec/mappo/seed{seed}_sep_runmax"),
    "mappo": ("Shared critic, shared network", "runs_dec/mappo/seed{seed}_runmax"),
    "mappo_lag": (
        "Shared critic with voltage constraint",
        "runs_dec/mappo_lagrangian/seed{seed}_gridrunmax",
    ),
    "fed": ("Federated learners", "runs_dec/ippo_fed/seed{seed}_fed"),
    "fed_dp": (
        "Federated learners with privacy (epsilon 1)",
        "runs_dec/ippo_fed/seed{seed}_fed_dp_e1",
    ),
    "mappo_dec": ("Shared critic, December reward", "runs_feeder/mappo/seed{seed}_mask"),
}
LABELS = {
    "none": "No control",
    "rule": "Rule with shield",
    "schedule": "Fixed timetable",
    "oracle_peak": "Best plan, peak only (perfect foresight)",
    "oracle_grid": "Best plan, voltage first (perfect foresight)",
    **{k: v[0] for k, v in LEARNERS.items()},
}


def shield(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Highest allowed level not above the requested one."""
    lv = np.arange(mask.shape[1])
    return np.where(mask & (lv[None, :] <= a[:, None]), lv[None, :], 0).max(axis=1)


def replay(env, day: int, choose) -> dict:
    """One day; ``choose(obs_matrix, t, mask)`` returns the (N,) curtailment levels."""
    agents = env.possible_agents
    obs, _ = env.reset(seed=day, options={"day": day})
    res, base, load, vm, lv, loading, low = [], [], [], [], [], [], []
    info = {}
    while env.agents:
        t = env._t
        a = np.asarray(choose(np.stack([obs[k] for k in agents]), t, env.action_mask()), dtype=int)
        obs, _, _, _, info = env.step({ag: int(a[i]) for i, ag in enumerate(agents)})
        first = info[agents[0]]
        res.append(first["p_res_mw"])
        base.append(first["p_base_mw"])
        load.append(env._last_mix["load_mw"])
        vm.append(np.asarray(env._last_pf.vm_pu, dtype=float))
        loading.append(first["loading_max"])
        low.append(first["cost_voltage"] > 0)  # the environment's own low-voltage count
        lv.append(a)
    ep = info[agents[0]]["episode"]
    vm = np.asarray(vm)
    return {
        "res": [round(float(x), 4) for x in res],
        "base": [round(float(x), 4) for x in base],
        "load": [round(float(x), 4) for x in load],
        # voltages in units of 0.0001 pu above 0.9000 (keeps the file small)
        "vm": [[int(round((float(v) - 0.9) * 1e4)) for v in row] for row in vm],
        "lv": ["".join(str(int(x)) for x in row) for row in lv],
        "loading": [round(float(x), 3) for x in loading],
        "low": "".join("1" if x else "0" for x in low),
        "cut": round(float(ep["peak_reduction_pct"]), 2),
        "lowv": int(ep["violations_by_constraint"]["voltage"]),
        "vmin": round(float(ep["vm_min_day"]), 4),
        "jain": round(float(ep["jain_frac"]), 3),
        "shed": round(100 * (1 - ep["energy_res_mwh"] / ep["energy_base_mwh"]), 2),
    }


def main() -> int:
    from govgridmarl.agents.heuristic import NoControl, RuleBasedDR
    from govgridmarl.agents.ppo_core import PPOFamilyAgent
    from govgridmarl.baselines import (
        env_day_inputs,
        fixed_schedule,
        optimal_plan,
        voltage_sensitivity,
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", default="london", choices=list(SETS))
    ap.add_argument("--stride", type=int, default=3, help="use every k-th validation day")
    ap.add_argument("--seed", type=int, default=0, help="which training seed of each learner")
    ap.add_argument("--time-limit", type=float, default=20.0)
    args = ap.parse_args()

    spec = SETS[args.set]
    ov = spec["overrides"]
    env = make_env("val", ov)  # validation homes; the locked test split is never opened here
    labels = env.dataset.day_labels
    kw = dict(
        n_levels=env.n_levels,
        max_curtail=env.max_curtail,
        rebound=env.rebound,
        rebound_steps=env.rebound_steps,
    )
    print(
        f"{env.dataset.source}\n{len(labels)} days, every {args.stride}th is replayed", flush=True
    )

    tr = make_env("train", ov)
    pick = np.linspace(0, len(tr.dataset.day_labels) - 1, 12).astype(int)
    sched = fixed_schedule(
        [env_day_inputs(tr, day=int(d)) for d in pick],
        tr.homes,
        tr.comfort_tol,
        time_limit=2 * args.time_limit,
        **kw,
    )
    print(f"fixed timetable on 12 training days: {sched.peak_reduction_pct:.2f} %", flush=True)

    def table(actions):
        return lambda obs, t, mask: shield(np.asarray(actions[:, t], dtype=int), mask)

    def heuristic(agent, masked):
        def choose(obs, t, mask):
            a, _, _ = agent.act(obs, env.state(), deterministic=True, mask=mask if masked else None)
            return a

        return choose

    policies = {}
    for key, (_, pattern) in LEARNERS.items():
        ck = REPO / "results" / pattern.format(seed=args.seed) / "checkpoints" / "final.pt"
        if not ck.exists():
            print(f"missing checkpoint, skipped: {ck}", flush=True)
            continue
        agent = PPOFamilyAgent.from_checkpoint(ck)
        policies[key] = heuristic(agent, bool(agent.cfg.extra.get("action_mask", False)))

    days = []
    for d in range(0, len(labels), max(1, args.stride)):
        runs = {
            "none": replay(env, d, heuristic(NoControl(), False)),
            "rule": replay(env, d, heuristic(RuleBasedDR(n_levels=env.n_levels), True)),
            "schedule": replay(env, d, table(sched.actions)),
        }
        base, flex = env_day_inputs(env, day=d)
        p = optimal_plan(base, flex, env.homes, env.comfort_tol, time_limit=args.time_limit, **kw)
        runs["oracle_peak"] = replay(env, d, table(p.actions))
        volt = voltage_sensitivity(env, base)
        volt["margin"] = 0.001
        g = optimal_plan(
            base, flex, env.homes, env.comfort_tol, volt=volt, time_limit=args.time_limit, **kw
        )
        runs["oracle_grid"] = replay(env, d, table(g.actions))
        for key, choose in policies.items():
            runs[key] = replay(env, d, choose)
        uncontrolled = runs["none"]["base"]  # the same for every controller
        for r in runs.values():
            del r["base"]
        days.append(
            {
                "date": str(labels[d]),
                "bound": round(float(p.bound_peak_reduction_pct), 2),
                "base": uncontrolled,
                "runs": runs,
            }
        )
        print(
            f"day {d:2d} {labels[d]} | "
            + " | ".join(f"{k} {r['cut']:.1f}%/{r['lowv']}lv" for k, r in runs.items()),
            flush=True,
        )

    net = env._pf.net
    out = {
        "set": args.set,
        "title": spec["title"],
        "note": spec["note"],
        "source": str(env.dataset.source),
        "seed": args.seed,
        "dt_hours": float(env.dt),
        "v_min": float(env.v_min),
        "n_bus": int(len(net.bus)),
        "lines": [[int(a), int(b)] for a, b in zip(net.line.from_bus, net.line.to_bus)],
        "agents": [
            {"bus": int(b), "group": str(g), "homes": int(round(h))}
            for b, g, h in zip(env._bus_idx, env.groups, env.homes)
        ],
        "labels": {k: v for k, v in LABELS.items() if k in days[0]["runs"]},
        "days": days,
    }
    dest = REPO / "results" / "grid_replay"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{args.set}.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {dest / (args.set + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
