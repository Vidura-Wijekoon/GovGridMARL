"""What is physically possible under measured flexibility? (December 2026 revision)

The flexible share of household load is the one input of the real-data experiments that is
not measured in London. This script recomputes the perfect-foresight optimum on the feeder
for three choices of that share (see ``scripts/analyse_real_flexibility.py``):

    assumed      15 / 25 / 35 %  - the values used since Month 2
    appliance    22 / 24 / 27 %  - measured share of the switched hot-water circuit (Ausgrid)
    behavioural  5.5 / 11 / 9.5 % - sized so that full curtailment equals the load reduction
                                    London households actually delivered under a high price

    python experiments/flex_scenarios.py --days 12
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "envs", REPO / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

SCENARIOS = {
    "assumed": {"low": 0.15, "mid": 0.25, "high": 0.35},
    "appliance": {"low": 0.22, "mid": 0.24, "high": 0.27},
    "behavioural": {"low": 0.055, "mid": 0.11, "high": 0.095},
}


def main() -> int:
    from feeder_benchmark import make_env
    from govgridmarl.baselines import env_day_inputs, optimal_plan, run_plan, voltage_sensitivity

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=12)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--time-limit", type=float, default=40.0)
    args = ap.parse_args()
    rows = []
    for name, shares in SCENARIOS.items():
        data = {
            "source": "lcl_daily",
            "path": None,
            "population": 0,
            "split": args.split,
            "cluster_size": 40,
            "flex_shares": shares,
        }
        env = make_env(args.split, {"data": data})
        kw = dict(
            n_levels=env.n_levels,
            max_curtail=env.max_curtail,
            rebound=env.rebound,
            rebound_steps=env.rebound_steps,
            time_limit=args.time_limit,
        )
        n = min(args.days, len(env.dataset.day_labels))
        step = max(1, len(env.dataset.day_labels) // n)
        for d in list(range(0, len(env.dataset.day_labels), step))[:n]:
            base, flex = env_day_inputs(env, day=d)
            p = optimal_plan(base, flex, env.homes, env.comfort_tol, **kw)
            volt = voltage_sensitivity(env, base)
            volt["margin"] = 0.001
            g = optimal_plan(base, flex, env.homes, env.comfort_tol, volt=volt, **kw)
            eg = run_plan(env, g.actions, day=d, seed=d)
            e0 = run_plan(env, g.actions * 0, day=d, seed=d)
            rows.append(
                {
                    "scenario": name,
                    "day": d,
                    "date": env.dataset.day_labels[d],
                    "flexible_share_of_energy": float(
                        env.dataset.flexible_kw.sum() / env.dataset.base_kw.sum()
                    ),
                    "bound_peak_pct": p.bound_peak_reduction_pct,
                    "grid_oracle_peak_pct": eg["peak_reduction_pct"],
                    "undervoltage_steps_none": e0["voltage_violation_hours"],
                    "undervoltage_steps_grid_oracle": eg["voltage_violation_hours"],
                }
            )
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "results" / "tables" / "revision_flex_scenarios.csv", index=False)
    print(df.groupby("scenario").mean(numeric_only=True).drop(columns="day").round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
