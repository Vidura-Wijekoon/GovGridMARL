"""Month-7 evaluation: federated vs centralised, privacy-utility curve (m7-t3, t7, t8, t11-t13).

Scores the final checkpoint of every run under ``results/runs_m7`` with the deterministic
policy on the evaluation protocol (20 days, seeds 10000-10019, training population) and on
two stress scenarios of the proposal (heatwave, 30 % communication loss), plus the fixed
policies as anchors.

Outputs (``results/tables``):
  ``month7_per_run.csv``     run x scenario KPIs
  ``month7_benchmark.csv``   mean and 95 % CI per configuration x scenario, privacy budget
  ``month7_stats.csv``       Welch test and Cliff's delta of every configuration against the
                             centralised reference and against non-private FedAvg
  ``month7_targets.csv``     peak / fairness / safety / epsilon check per configuration
Figures (``results/figures``): ``month7_privacy_utility.png``, ``month7_training_curves.png``.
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

from consolidate_month6 import KPIS, env_for, rollout  # noqa: E402
from govgridmarl.evaluation import check_targets, ci95  # noqa: E402
from govgridmarl.evaluation.stats import welch  # noqa: E402

NICE = {
    "cen_ippo": "Centralised IPPO + mask",
    "fed": "FedAvg (no privacy noise)",
    "fed_dp_e8": "FedAvg + DP, eps = 8",
    "fed_dp_e3": "FedAvg + DP, eps = 3",
    "fed_dp_e1": "FedAvg + DP, eps = 1",
    "fed_dp_e0.5": "FedAvg + DP, eps = 0.5",
    "fed_dp_e1_decay": "FedAvg + DP, eps = 1, step decay",
    "fed_dp_e1_big": "FedAvg + DP, eps = 1, step decay, 256 days per round",
    "fed_public_pop0": "Public pre-training only (eps = 0)",
    "fed_dp_e1_pub": "Public pre-training + DP, eps = 1",
    "fed_dp_e0.5_pub": "Public pre-training + DP, eps = 0.5",
    "fed_lcl": "London: FedAvg (no privacy noise)",
    "fed_dp_e1_lcl": "London: FedAvg + DP, eps = 1",
    "fed_public_pop0_on_lcl": "London: public pre-training only (eps = 0)",
    "fed_dp_e1_pub_lcl": "London: public pre-training + DP, eps = 1",
    "heuristic+mask_lcl": "London: rule-based + mask",
    "heuristic_lcl": "London: rule-based",
    "heuristic+mask": "Rule-based + mask",
    "heuristic": "Rule-based",
    "none": "No control",
}
ORDER = list(NICE)
EPS_TARGET = 1.0
PRIVATE_POPULATION = 42


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run-root",
        nargs="+",
        default=["results/runs_m7", "results/runs_m7b", "results/runs_m7c", "results/runs_m7d"],
    )
    ap.add_argument("--n-days", type=int, default=20)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = REPO_ROOT / args.out
    fig_dir, tab_dir = out / "figures", out / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    from govgridmarl.agents.heuristic import NoControl, RuleBasedDR
    from govgridmarl.agents.ppo_core import PPOFamilyAgent

    runs = []
    cks = [
        c
        for r in args.run_root
        for c in sorted((REPO_ROOT / r).glob("*/seed*/checkpoints/final.pt"))
    ]
    for ck in cks:
        rd = ck.parents[1]
        m = re.match(r"seed(\d+)_(.+)$", rd.name)
        if not m or not (rd / "config.yaml").exists():
            continue
        agent = PPOFamilyAgent.from_checkpoint(ck)
        hist = pd.read_csv(rd / "metrics.csv")
        dp_on = bool(getattr(agent, "dp_enabled", False))
        runs.append(
            {
                "label": m.group(2),
                "seed": int(m.group(1)),
                "cfg": OmegaConf.load(rd / "config.yaml"),
                "agent": agent,
                "mask": bool(agent.cfg.extra.get("action_mask", False)),
                "hist": hist,
                "eps_record": float(agent.eps_record)
                if dp_on
                else (0.0 if m.group(2) == "fed_public_pop0" else float("inf")),
                "sigma": float(agent.dp_sigma) if dp_on else 0.0,
                "eps_cumulative": float(hist["dp_epsilon_cumulative"].iloc[-1])
                if dp_on
                else float("inf"),
                "rounds": int(hist["update"].iloc[-1]),
            }
        )
    print(f"{len(runs)} runs: {sorted({r['label'] for r in runs})}")
    if not runs:
        return 1
    days = [10_000 + k for k in range(args.n_days)]
    scenarios = (
        ("nominal", {}, 1.0, 0.0),
        ("heatwave", {"background_factor": 1.25}, 1.3, 0.0),
        ("comm_failure_30", {}, 1.0, 0.3),
    )
    rows = []

    def score(label, seed, cfg, agent, mask, extra=None):
        for scen, over, ds, drop in scenarios:
            rng = np.random.default_rng(1234 + seed)
            if (
                label == "fed_public_pop0"
            ):  # trained on public synthetic households, scored on the private ones
                over = dict(over, population=PRIVATE_POPULATION)
            env = env_for(cfg, **over)
            res = [rollout(env, agent, d, ds, mask, drop, rng) for d in days]
            row = {"label": label, "seed": seed, "scenario": scen, **(extra or {})}
            row.update({k: float(np.mean([x[k] for x in res])) for k in KPIS})
            rows.append(row)
            if scen == "nominal":
                print(
                    f"  {label:16s} s{seed} | peak {row['peak_reduction_pct']:5.2f}% | "
                    f"Jf {row['jain_frac']:.3f} | viol {row['violation_rate']:.3f}",
                    flush=True,
                )

    for r in runs:
        score(
            r["label"],
            r["seed"],
            r["cfg"],
            r["agent"],
            r["mask"],
            {k: r[k] for k in ("eps_record", "sigma", "eps_cumulative", "rounds")},
        )
    ref_cfg = runs[0]["cfg"]
    lcl_cfg = next(
        (r["cfg"] for r in runs if str(r["cfg"].env.data.get("source", "")) == "lcl"), None
    )
    if lcl_cfg is not None:  # real households: the public model without fine-tuning, and the rule
        for r in runs:
            if r["label"] == "fed_public_pop0":
                extra = {
                    "eps_record": 0.0,
                    "sigma": 0.0,
                    "eps_cumulative": 0.0,
                    "rounds": r["rounds"],
                }
                score("fed_public_pop0_on_lcl", r["seed"], lcl_cfg, r["agent"], r["mask"], extra)
        score("heuristic_lcl", 0, lcl_cfg, RuleBasedDR(), False)
        score("heuristic+mask_lcl", 0, lcl_cfg, RuleBasedDR(), True)
    for name, pol, um in (
        ("none", NoControl(), False),
        ("heuristic", RuleBasedDR(), False),
        ("heuristic+mask", RuleBasedDR(), True),
    ):
        score(name, 0, ref_cfg, pol, um)

    per = pd.DataFrame(rows)
    per.to_csv(tab_dir / "month7_per_run.csv", index=False)
    g = per.groupby(["label", "scenario"])
    bench = (
        g[KPIS]
        .mean()
        .add_suffix("_mean")
        .join(g[KPIS].agg(ci95).add_suffix("_ci95"))
        .join(g[["eps_record", "sigma", "eps_cumulative", "rounds"]].first())
        .join(g.size().rename("n_seeds"))
        .reset_index()
    )
    bench["name"] = bench.label.map(NICE).fillna(bench.label)
    bench["order"] = bench.label.map({k: i for i, k in enumerate(ORDER)}).fillna(99)
    bench = bench.sort_values(["scenario", "order"]).drop(columns="order")
    bench.to_csv(tab_dir / "month7_benchmark.csv", index=False)

    nom = per[per.scenario == "nominal"]
    st, tg = [], []
    PAIRS = {
        "fed_dp_e1_pub": ("fed_public_pop0", "fed_dp_e1"),
        "fed_dp_e1_big": ("fed_dp_e1",),
        "fed_dp_e1_decay": ("fed_dp_e1",),
        "fed_dp_e1_lcl": ("fed_lcl",),
        "fed_dp_e1_pub_lcl": ("fed_lcl", "fed_public_pop0_on_lcl", "fed_dp_e1_lcl"),
        "fed_public_pop0_on_lcl": ("fed_lcl",),
    }
    for label, d in nom.groupby("label"):
        bases = (
            PAIRS.get(label, ())
            if label.endswith("lcl")
            else ("cen_ippo", "fed", *PAIRS.get(label, ()))
        )
        for base in bases:
            b = nom[nom.label == base]
            if label == base or b.empty or len(d) < 2:
                continue
            for kpi in ("peak_reduction_pct", "jain_frac", "return"):
                p, delta = welch(d[kpi], b[kpi])
                st.append(
                    {
                        "label": label,
                        "against": base,
                        "kpi": kpi,
                        "diff": float(d[kpi].mean() - b[kpi].mean()),
                        "p_welch": p,
                        "cliffs_delta": delta,
                        "n": len(d),
                    }
                )
        chk = check_targets(
            {
                "peak_reduction_pct": d.peak_reduction_pct.mean(),
                "jain_index": d.jain_frac.mean(),
                "violation_rate": d.violation_rate.mean(),
            }
        )
        eps = (
            float(d.eps_record.iloc[0])
            if "eps_record" in d and d.eps_record.notna().any()
            else float("nan")
        )
        tg.append(
            {
                "label": label,
                "peak_reduction_pct": d.peak_reduction_pct.mean(),
                "peak_ok": chk.results["peak_reduction_pct"]["ok"],
                "jain_frac": d.jain_frac.mean(),
                "fairness_ok": chk.results["jain_index"]["ok"],
                "violation_rate": d.violation_rate.mean(),
                "safety_ok": chk.results["violation_rate"]["ok"],
                "eps_record": eps,
                "privacy_ok": bool(eps <= EPS_TARGET + 1e-6),
                "seeds_meeting_peak": int((d.peak_reduction_pct >= 15.0).sum()),
                "n_seeds": len(d),
            }
        )
    pd.DataFrame(st).to_csv(tab_dir / "month7_stats.csv", index=False)
    tgt = pd.DataFrame(tg)
    tgt.to_csv(tab_dir / "month7_targets.csv", index=False)
    with pd.option_context("display.width", 220):
        cols = [
            "name",
            "n_seeds",
            "eps_record",
            "eps_cumulative",
            "peak_reduction_pct_mean",
            "peak_reduction_pct_ci95",
            "jain_frac_mean",
            "violation_rate_mean",
            "return_mean",
        ]
        for scen in ("nominal", "heatwave", "comm_failure_30"):
            print(f"\n== {scen}")
            print(bench[bench.scenario == scen][cols].round(3).to_string(index=False))
        print("\n== targets (nominal)")
        print(tgt.round(3).to_string(index=False))
        print("\n== statistics (nominal)")
        print(pd.DataFrame(st).round(4).to_string(index=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = bench[bench.scenario == "nominal"].set_index("label")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    dp = b[b.index.isin(["fed_dp_e8", "fed_dp_e3", "fed_dp_e1", "fed_dp_e0.5"])].sort_values(
        "eps_record"
    )
    extra = [
        ("fed_dp_e1_decay", "s", "C1"),
        ("fed_dp_e1_big", "D", "C4"),
        ("fed_dp_e1_pub", "^", "C5"),
        ("fed_dp_e0.5_pub", "v", "C6"),
    ]
    for ax, kpi, ylab in (
        (axes[0], "peak_reduction_pct", "Peak reduction (%)"),
        (axes[1], "jain_frac", "Jain index (relative burden)"),
    ):
        ax.errorbar(
            dp.eps_record,
            dp[f"{kpi}_mean"],
            yerr=dp[f"{kpi}_ci95"],
            marker="o",
            capsize=3,
            label="FedAvg + DP",
        )
        for lab, mk, c in extra:
            if lab in b.index:
                ax.errorbar(
                    [b.loc[lab, "eps_record"] * 1.06],
                    [b.loc[lab, f"{kpi}_mean"]],
                    yerr=[b.loc[lab, f"{kpi}_ci95"]],
                    marker=mk,
                    color=c,
                    capsize=3,
                    ls="none",
                    label=NICE[lab].replace("FedAvg + DP, ", ""),
                )
        for lab, c in (("fed", "C2"), ("cen_ippo", "C3"), ("heuristic+mask", "0.5")):
            if lab in b.index:
                ax.axhline(b.loc[lab, f"{kpi}_mean"], color=c, ls="--", lw=1.2, label=NICE[lab])
                if b.loc[lab, f"{kpi}_ci95"] > 0:
                    ax.axhspan(
                        b.loc[lab, f"{kpi}_mean"] - b.loc[lab, f"{kpi}_ci95"],
                        b.loc[lab, f"{kpi}_mean"] + b.loc[lab, f"{kpi}_ci95"],
                        color=c,
                        alpha=0.08,
                    )
        ax.axvline(EPS_TARGET, color="k", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 3, 8])
        ax.set_xticklabels(["0.5", "1", "3", "8"])
        ax.minorticks_off()
        ax.set_xlabel("epsilon per household-day (delta = 1e-5)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    axes[0].axhline(15.0, color="r", lw=0.8)
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Privacy-utility trade-off, IEEE-14, 20 protocol days, 3 seeds (mean, 95 % CI)")
    fig.tight_layout()
    fig.savefig(fig_dir / "month7_privacy_utility.png", dpi=160)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for lab in ORDER:
        hs = [r["hist"] for r in runs if r["label"] == lab]
        if not hs:
            continue
        n = min(len(h) for h in hs)
        y = np.stack(
            [h["peak_reduction_pct"].rolling(10, min_periods=1).mean().to_numpy()[:n] for h in hs]
        )
        x = hs[0]["timesteps"].to_numpy()[:n]
        ax.plot(x, y.mean(0), label=NICE[lab])
        ax.fill_between(x, y.min(0), y.max(0), alpha=0.12)
    ax.axhline(15.0, color="r", lw=0.8)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("training peak reduction (%), 10-round mean")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "month7_training_curves.png", dpi=160)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
