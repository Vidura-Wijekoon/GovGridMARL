"""Timing picture for the timetable-gap report: when does each controller curtail?

Reads ``results/tables/timetable_gap_profile_<tag>.csv`` (written by ``timetable_gap.py``) and
draws, as two panels on one time axis,

    top     the feeder's residential load without control (mean of the validation days)
    bottom  the mean curtailment level of each controller per half-hour

    python experiments/timetable_gap_figure.py --tag dec --methods schedule mappo_mask oracle_peak
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LABELS = {
    "schedule": "Fixed timetable",
    "oracle_peak": "Best possible plan",
    "mappo_mask": "Learner, December reward",
    "mappo_runmax": "Learner, daily-peak reward",
    "mappo_peakonly": "Learner, peak term only",
    "mappo_sep": "Learner, one network per agent",
    "mappo_long": "Learner, longer training",
    "mappo_sep_runmax": "Learner, both changes",
    "mappo_runmax_g1": "Learner, daily-peak reward, no discounting",
}
COLORS = ["#257de0", "#f47230", "#00b894", "#8e5bd9"]  # validated categorical order
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="dec")
    ap.add_argument("--methods", nargs="*", default=["schedule", "mappo_mask", "oracle_peak"])
    ap.add_argument("--out", default="docs/reports/figures/timetable_gap_timing.png")
    args = ap.parse_args()

    df = pd.read_csv(REPO / "results" / "tables" / f"timetable_gap_profile_{args.tag}.csv")
    hours = df[df.method == "none"].slot.to_numpy() / 2.0
    base = df[df.method == "none"].base_mw.to_numpy()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(8.6, 5.6), sharex=True, height_ratios=[1, 1.25], constrained_layout=True
    )
    a.plot(hours, base, color=INK2, lw=2)
    a.fill_between(hours, 0, base, color=INK2, alpha=0.08, lw=0)
    win = base >= 0.9 * base.max()
    for ax in (a, b):
        ax.axvspan(hours[win].min(), hours[win].max() + 0.5, color="#fbb315", alpha=0.12, lw=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#c2c2c2")
        ax.tick_params(colors=INK2, length=3)
    a.set_ylim(0, base.max() * 1.18)
    a.set_ylabel("Load without control (MW)", color=INK2)
    a.set_title(
        "When each controller curtails (mean of the validation days)",
        loc="left",
        color=INK,
        fontsize=11.5,
        fontweight="bold",
    )
    a.text(
        hours[win].mean() + 0.25,
        base.max() * 1.08,
        "peak window",
        ha="center",
        color="#8a5a00",
        fontsize=9,
    )
    for c, m in zip(COLORS, args.methods):
        d = df[df.method == m]
        if d.empty:
            print(f"no profile for {m}")
            continue
        b.plot(d.slot.to_numpy() / 2.0, d.level.to_numpy(), color=c, lw=2, label=LABELS.get(m, m))
    b.set_ylabel("Mean curtailment level (0 to 4)", color=INK2)
    b.set_xlabel("Hour of the day", color=INK2)
    b.set_xlim(0, 24)
    b.set_xticks(range(0, 25, 3))
    b.set_ylim(0, None)
    b.legend(frameon=False, loc="upper left", fontsize=9.5, labelcolor=INK)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
