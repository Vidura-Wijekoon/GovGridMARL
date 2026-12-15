"""One summary table for the feeder benchmark (December 2026 revision).

Joins the per-day rows written by ``feeder_benchmark.py`` (baselines, optimum, learners) and
reports, per method:

    peak cut: mean over days (seed-averaged), 95 % bootstrap interval over days, IQM
    share of the perfect-foresight optimum on the same days
    half-hours below the voltage limit per day, share of days without any
    comfort-limit violations per day, Jain index of the curtailed fraction
    paired difference to the fixed timetable on the same days (Wilcoxon signed-rank, Holm)
    seed-to-seed spread of the mean (learners)

    python experiments/feeder_summary.py                       # London validation
    python experiments/feeder_summary.py --tags ausgrid --out feeder_val_ausgrid_stats
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "envs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from govgridmarl.evaluation.stats import bootstrap_ci, ci95, holm, iqm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--tags", nargs="*", default=["baselines", "learners"])
    ap.add_argument("--out", default="feeder_val_stats")
    ap.add_argument("--reference", default="schedule", help="method for the paired comparison")
    args = ap.parse_args()

    tables = REPO / "results" / "tables"
    frames = []
    for tag in args.tags:
        f = tables / f"feeder_benchmark_{args.split}_{tag}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    if not frames:
        print("no benchmark tables found")
        return 1
    df = pd.concat(frames, ignore_index=True)
    # the same baseline can be in several files: keep one row per (method, seed, date)
    df = df.drop_duplicates(subset=["method", "seed", "date"], keep="first")

    # seed-averaged value per (method, day): the unit of analysis is the day
    cols = ["peak_reduction_pct", "undervoltage_steps", "comfort_steps", "jain_frac", "vm_min"]
    day = df.groupby(["method", "date"])[cols].mean().reset_index()
    peak = day.pivot(index="date", columns="method", values="peak_reduction_pct")
    uv = day.pivot(index="date", columns="method", values="undervoltage_steps")
    opt = peak["oracle_peak"] if "oracle_peak" in peak else None
    ref = peak[args.reference] if args.reference in peak else None

    rows, pvals, pidx = [], [], []
    for m in peak.columns:
        x = peak[m].dropna().to_numpy()
        lo, hi = bootstrap_ci(x)
        r = {
            "method": m,
            "days": x.size,
            "seeds": int(df[df.method == m].seed.nunique()),
            "peak_cut_pct": x.mean(),
            "peak_ci_lo": lo,
            "peak_ci_hi": hi,
            "peak_iqm": iqm(x),
            "days_with_negative_peak_cut": int((x < 0).sum()),
            "undervoltage_halfhours_per_day": uv[m].mean(),
            "days_without_undervoltage_pct": 100 * float((uv[m].dropna() == 0).mean()),
            "comfort_violations_per_day": day[day.method == m].comfort_steps.mean(),
            "jain_fraction": day[day.method == m].jain_frac.mean(),
            "lowest_voltage_mean": day[day.method == m].vm_min.mean(),
        }
        if opt is not None:
            r["share_of_optimum_pct"] = 100 * x.mean() / opt.mean()
        s = df[df.method == m].groupby("seed").peak_reduction_pct.mean()
        r["seed_min"], r["seed_max"] = s.min(), s.max()
        r["seed_std"] = float(s.std(ddof=1)) if len(s) > 1 else float("nan")
        r["seed_ci95"] = ci95(
            s.to_numpy()
        )  # half-width of the 95 % interval of the mean over seeds
        su = df[df.method == m].groupby("seed").undervoltage_steps.mean()
        r["uv_seed_min"], r["uv_seed_max"] = su.min(), su.max()
        if ref is not None and m != args.reference and m != "none":
            from scipy import stats

            d = (peak[m] - ref).dropna().to_numpy()
            r["diff_to_reference"] = d.mean()
            r["days_better_than_reference"] = int((d > 0).sum())
            if np.any(d != 0):
                pvals.append(float(stats.wilcoxon(d).pvalue))
                pidx.append(len(rows))
            du = (uv[m] - uv[args.reference]).dropna().to_numpy()
            r["uv_diff_to_reference"] = du.mean()
            r["uv_p_raw"] = float(stats.wilcoxon(du).pvalue) if np.any(du != 0) else float("nan")
        rows.append(r)
    if pvals:
        for i, p_adj, p_raw in zip(pidx, holm(pvals), pvals, strict=True):
            rows[i]["p_raw"], rows[i]["p_holm"] = p_raw, p_adj

    out = pd.DataFrame(rows).sort_values("peak_cut_pct", ascending=False)
    out.to_csv(tables / f"{args.out}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
