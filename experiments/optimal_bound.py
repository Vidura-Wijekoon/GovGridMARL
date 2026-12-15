"""Upper bound on peak reduction for the Phase 1-3 setting (IEEE-14, 14 agents, hourly).

For each protocol day it solves the perfect-foresight plan of ``govgridmarl.baselines`` and
executes it in the environment. The mean bound is the number every result of Months 3-7
should be read against: no controller that keeps every comfort limit can do better.

    python experiments/optimal_bound.py            # synthetic population 42 and London (mean-day) clusters
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "envs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

DAYS = range(10_000, 10_020)  # the 20 protocol days of docs/evaluation_protocol.md


def main() -> int:
    from govgrid_envs import GridMARLEnv
    from govgridmarl.baselines import env_day_inputs, optimal_plan, run_plan
    from govgridmarl.data import load_dataset

    rows = []
    for name, ds in (
        ("synthetic_pop42", None),
        ("lcl_meanday_pop42", load_dataset("lcl", 14, 24, 42)),
    ):
        env = GridMARLEnv(n_households=14, seed=42, dataset=ds, pf_backend="numpy")
        for s in DAYS:
            base, flex = env_day_inputs(env, seed=s)
            p = optimal_plan(base, flex, env.homes, env.comfort_tol, time_limit=60)
            ep = run_plan(env, p.actions, seed=s)
            rows.append(
                {
                    "population": name,
                    "day": s,
                    "optimum_pct": ep["peak_reduction_pct"],
                    "bound_pct": p.bound_peak_reduction_pct,
                    "violation_rate": ep["violation_rate"],
                    "jain_frac": ep["jain_frac"],
                }
            )
    df = pd.DataFrame(rows)
    out = REPO / "results" / "tables" / "revision_ieee14_bound.csv"
    df.to_csv(out, index=False)
    print(
        df.groupby("population")[["optimum_pct", "bound_pct", "violation_rate", "jain_frac"]]
        .agg(["mean", "min", "max"])
        .round(3)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
