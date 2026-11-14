#!/usr/bin/env python3
"""Build ``test.html`` - the interactive stage explorer - from the current results.

Reads ``results/tables/month6_summary.csv`` / ``month6_targets.csv`` (written by
``experiments/consolidate_month6.py``), measures the two household populations and the
learned curtailment pattern with short rollouts, and injects everything as JSON into
``scripts/templates/test_page.html``. The page is self-contained (no network access).

Usage:  python scripts/build_test_page.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "envs"):
    sys.path.insert(0, str(p))
warnings.filterwarnings("ignore")

PEAK = [16, 17, 18, 19, 20]
NAMES = {
    ("fixed", "none"): "No control",
    ("fixed", "heuristic"): "Rule-based DR",
    ("fixed", "heuristic+mask"): "Rule-based DR + comfort mask",
    ("ppo", "eff_p42"): "PPO centralised, efficiency only",
    ("ippo", "eff_p42"): "IPPO, efficiency only",
    ("mappo", "eff_p42"): "MAPPO, efficiency only (Phase 1)",
    ("mappo", "unc_p42"): "MAPPO + fairness shaping",
    ("mappo_lagrangian", "joint_p42"): "Joint Lagrangian (safety + fairness)",
    ("mappo", "mask_p42"): "MAPPO + comfort mask",
    ("mappo_lagrangian", "jointmask_p42"): "Joint Lagrangian + mask",
    ("mappo", "unc_lcl"): "London homes: MAPPO + fairness shaping",
    ("mappo_lagrangian", "joint_lcl"): "London homes: joint Lagrangian",
    ("mappo", "mask_lcl"): "London homes: MAPPO + comfort mask",
    ("mappo", "unc118"): "IEEE-118: MAPPO + fairness shaping",
    ("mappo", "mask118"): "IEEE-118: MAPPO + comfort mask",
    ("mappo_lagrangian", "joint118"): "IEEE-118: joint Lagrangian",
}
SCEN = [
    ("nominal", "Nominal days"),
    ("heatwave", "Heat wave"),
    ("comm_failure_30", "Comms loss 30 %"),
    ("comm_failure_60", "Comms loss 60 %"),
    ("transfer_pop0", "Unseen households"),
]
SCEN_NOTES = {
    "nominal": "20 protocol days on the households each policy was trained on.",
    "heatwave": "Demand x 1.3 and background load x 1.25. Thermal overloads here cannot be relieved by residential flexibility.",
    "comm_failure_30": "Each household loses the price, PV and network broadcast in 30 % of hours and acts on the last value received.",
    "comm_failure_60": "Broadcast lost in 60 % of hours.",
    "transfer_pop0": "Policies trained on population 42 applied to a population they never saw.",
}


def population_stats(ds, label, note, learned):
    from govgridmarl.data import GROUPS

    agg = ds.base_kw.sum(axis=0)
    hp = int(agg.argmax())
    out = {
        "label": label,
        "note": note,
        "homes": {},
        "flexPeak": {},
        "flexDay": {},
        "flexAtPeak": {},
        "loadAtPeak": {},
        "learned": learned,
    }
    groups = np.asarray(ds.groups)
    for g in GROUPS:
        m = groups == g
        out["homes"][g] = int(m.sum())
        out["flexPeak"][g] = float(ds.flexible_kw[m][:, PEAK].sum(axis=1).mean() * ds.dt_hours)
        out["flexDay"][g] = float(ds.flexible_kw[m].sum(axis=1).mean() * ds.dt_hours)
        out["flexAtPeak"][g] = float(ds.flexible_kw[m][:, hp].mean())
        out["loadAtPeak"][g] = float(ds.base_kw[m][:, hp].mean())
    return out


def calibrate_learned(stats, measured_peak_pct):
    """Scale of the page's one-line peak model, fitted on the learned policy.

    The calculator estimates the peak cut as (curtailed flexible load at the peak hour) /
    (load at the peak hour) x factor. The factor absorbs rebound and the shift of the peak
    to a neighbouring hour; it is fitted so that the learned policy's curtailment pattern
    reproduces the peak reduction measured for it on the 20 protocol days.
    """
    lf = stats["learned"]
    naive = sum(stats["homes"][g] * lf[g] * stats["flexAtPeak"][g] for g in stats["homes"]) / sum(
        stats["homes"][g] * stats["loadAtPeak"][g] for g in stats["homes"]
    )
    return float(measured_peak_pct / max(naive * 100.0, 1e-9)), float(measured_peak_pct)


def learned_pattern(run_dir, env):
    """Mean curtailment fraction at 16-20 h by income group for a trained policy."""
    from govgridmarl.agents.ppo_core import PPOFamilyAgent

    ck = run_dir / "checkpoints" / "final.pt"
    if not ck.exists():
        return {"low": 0.6, "mid": 0.6, "high": 0.6}
    ag = PPOFamilyAgent.from_checkpoint(ck)
    acc = {g: [] for g in ("low", "mid", "high")}
    A = env.possible_agents
    for d in range(10_000, 10_005):
        obs, _ = env.reset(seed=d, options={"day_scale": 1.0})
        while env.agents:
            t = env._t
            o = np.stack([obs[a] for a in A])
            a, _, _ = ag.act(o, env.state(), deterministic=True)
            obs, _, _, _, info = env.step({x: int(a[i]) for i, x in enumerate(A)})
            if t in PEAK:
                for i, x in enumerate(A):
                    acc[env.groups[i]].append(info[x]["curtail_frac"])
    return {g: round(float(np.mean(v)), 2) if v else 0.0 for g, v in acc.items()}


def main() -> int:
    from govgrid_envs import GridMARLEnv
    from govgridmarl.data import generate_profiles, load_lcl

    tab = REPO / "results" / "tables"
    summ = pd.read_csv(tab / "month6_summary.csv")
    tg = pd.read_csv(tab / "month6_targets.csv")
    results = []
    for _, r in summ.iterrows():
        name = NAMES.get((r.learner, r.label))
        if name is None or r.scenario not in dict(SCEN):
            continue
        results.append(
            {
                "name": name,
                "scenario": r.scenario,
                "n": int(r.n_seeds),
                **{
                    k: float(r[f"{k}_mean"])
                    for k in (
                        "peak_reduction_pct",
                        "violation_rate",
                        "viol_comfort",
                        "jain_frac",
                        "jain_index",
                        "cost_total",
                    )
                },
            }
        )
    order = list(NAMES.values())
    results.sort(key=lambda x: order.index(x["name"]))

    def tget(learner, label, col, default=float("nan")):
        d = tg[(tg.learner == learner) & (tg.label == label)]
        return float(d[col].iloc[0]) if len(d) else default

    pops = {}
    syn = generate_profiles(14, 24, seed=42)
    env_s = GridMARLEnv(n_households=14, seed=0, dataset=syn)
    st = population_stats(
        syn,
        "Synthetic population 42",
        "Calibrated synthetic households (flexible energy differs 7-fold between clusters). The peak estimate is a one-line model fitted on the learned policy; the trained agents are evaluated with the full AC power flow.",
        learned_pattern(REPO / "results/runs_m6/mappo_lagrangian/seed0_joint_p42", env_s),
    )
    st["reboundFactor"], st["fullCut"] = calibrate_learned(
        st, tget("mappo_lagrangian", "joint_p42", "peak_reduction_pct")
    )
    pops["synthetic"] = st
    if (REPO / "data/processed/lcl_profiles.npz").exists():
        lcl = load_lcl(14, 24, seed=42)
        env_l = GridMARLEnv(n_households=14, seed=0, dataset=lcl)
        st = population_stats(
            lcl,
            "Real London households (LCL)",
            "Clusters of 40 real homes per agent from the Low Carbon London trial, stratified by ACORN group. Real evening load is a flat plateau, so the reachable peak cut is about 11-12 %, below the 15 % target. The peak estimate is a one-line model fitted on the learned policy.",
            learned_pattern(REPO / "results/runs_m6/mappo_lagrangian/seed0_joint_lcl", env_l),
        )
        st["reboundFactor"], st["fullCut"] = calibrate_learned(
            st, tget("mappo_lagrangian", "joint_lcl", "peak_reduction_pct")
        )
        pops["lcl"] = st

    has118 = bool(len(tg[tg.case == "ieee118"]))
    has_lcl = bool(len(tg[tg.label == "joint_lcl"]))
    j_peak, j_ci = (
        tget("mappo_lagrangian", "joint_p42", "peak_reduction_pct"),
        tget("mappo_lagrangian", "joint_p42", "peak_ci95"),
    )
    j_viol = tget("mappo_lagrangian", "joint_p42", "violation_rate")
    u_viol = tget("mappo", "unc_p42", "violation_rate")
    _m_peak, _m_viol = (
        tget("mappo", "mask_p42", "peak_reduction_pct"),
        tget("mappo", "mask_p42", "violation_rate"),
    )
    j_pass = tg[(tg.learner == "mappo_lagrangian") & (tg.label == "joint_p42")].seeds_passing.iloc[
        0
    ]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()

    def st118(s_done, s_wait):
        return s_done if has118 else s_wait

    data = {
        "snapshot": datetime.now().strftime("%d %b %Y %H:%M"),
        "commit": commit,
        "phases": [
            {
                "id": "P1",
                "name": "Foundation & baseline",
                "window": "Jun–Aug",
                "cls": "done",
                "pct": 100,
                "gate": "≥ 50 papers reviewed; baseline MARL converges on IEEE-14",
                "detail": "Complete. Environment, PPO / IPPO / MAPPO baselines, evaluation protocol. The five-seed confirmation that was open since September ran this month.",
            },
            {
                "id": "P2",
                "name": "Fairness & safety",
                "window": "Sep–Nov",
                "cls": "cur",
                "pct": 85,
                "gate": "Jain ≥ 0.85; ≥ 15 % peak cut; zero safety violations",
                "detail": f"Months 4–5 complete, Month 6 experiments finished and evaluated. Joint agent on five seeds: {j_peak:.1f} % peak cut, {j_viol:.3f} violating hours, {j_pass} seeds meet all three targets. Open: milestone report, chapter updates, release tag, gate review.",
            },
            {
                "id": "P3",
                "name": "Privacy, explainability, audit",
                "window": "Dec–Feb",
                "cls": "",
                "pct": 0,
                "gate": "ε ≤ 1.0; SHAP fidelity ≥ 90 %; audit coverage 100 %",
                "detail": "Not started. Federated averaging and differential privacy in December, SHAP in January, audit layer and runtime guardrail in February.",
            },
            {
                "id": "P4",
                "name": "Integration & compliance",
                "window": "Mar–Apr",
                "cls": "",
                "pct": 0,
                "gate": "End-to-end pipeline; EU AI Act Annex IV checklist",
                "detail": "Not started. Note the EU AI Act high-risk date moved to 2 December 2027.",
            },
            {
                "id": "P5",
                "name": "Submission",
                "window": "May 2027",
                "cls": "",
                "pct": 0,
                "gate": "Thesis submitted; public repo with CI",
                "detail": "Not started.",
            },
        ],
        "kpis": [
            {"v": f"{j_peak:.1f} %", "l": f"peak cut, joint agent, 5 seeds (± {j_ci:.2f})"},
            {
                "v": f"{j_viol:.3f}",
                "l": f"violating hours, joint agent (unconstrained: {u_viol:.2f})",
            },
            {
                "v": f"{tget('mappo_lagrangian', 'joint_p42', 'jain_frac'):.2f}",
                "l": "Jain index on relative burden (target ≥ 0.85)",
            },
            {"v": "5,402", "l": "real London households now in the data pipeline"},
        ],
        "tasks": [
            {
                "n": 1,
                "t": "Attempt IEEE-118 scale-up",
                "s": st118("done", "running"),
                "e": "60 agents on case118, envelope-based ratings, action masking; "
                + st118("three 100k-step runs evaluated", "three runs still training"),
            },
            {
                "n": 2,
                "t": "Assess IEEE-118 feasibility",
                "s": "pending",
                "e": "13 ms per step measured; scope decision note still to write",
            },
            {
                "n": 3,
                "t": "Re-run on larger / contingency cases",
                "s": "done",
                "e": "Heat wave, communication loss, N-1 outages, unseen households: <code>results/tables/month6_summary.csv</code>",
            },
            {
                "n": 4,
                "t": "Robustness across profiles & seeds",
                "s": "done" if has_lcl else "pending",
                "e": "Five seeds at 500k steps, five synthetic populations, real London households",
            },
            {
                "n": 5,
                "t": "Threshold sensitivity analysis",
                "s": "done",
                "e": "Comfort tolerance × 0.8–1.2 and thermal rating × 1.3–1.6 sweeps evaluated",
            },
            {
                "n": 6,
                "t": "Consolidate Phase-2 results",
                "s": "pending",
                "e": "Tables and figures written; the report text is missing",
            },
            {
                "n": 7,
                "t": "Build reproducibility scripts",
                "s": "done",
                "e": "<code>scripts/reproduce.sh</code>, <code>make reproduce</code>",
            },
            {
                "n": 8,
                "t": "Phase-2 milestone report",
                "s": "todo",
                "e": "To write from the Month 6 tables",
            },
            {
                "n": 9,
                "t": "Internal code review & refactor",
                "s": "pending",
                "e": "Power-flow backend and observation builder refactored; trainer review open",
            },
            {
                "n": 10,
                "t": "Literature refresh",
                "s": "done",
                "e": "<code>docs/lit_notes/lit_refresh_2026-11.md</code> (13 new works, AI Act date change)",
            },
            {
                "n": 11,
                "t": "Draft workshop paper",
                "s": "todo",
                "e": "Candidate story: zero violations without peak loss, mask versus Lagrangian",
            },
            {"n": 12, "t": "Prepare submission (optional)", "s": "todo", "e": "Depends on task 11"},
            {
                "n": 13,
                "t": "Update Methods + Results chapters",
                "s": "todo",
                "e": "Chapters 3–5 need the five-seed, real-data and mask results",
            },
            {"n": 14, "t": "Back up & tag release", "s": "todo", "e": "Changelog 0.6.0 and tag"},
            {"n": 15, "t": "Phase-2 gate review", "s": "todo", "e": "Needs the supervisor"},
        ],
        "scenarios": [list(x) for x in SCEN if any(r["scenario"] == x[0] for r in results)],
        "scenarioNotes": SCEN_NOTES,
        "results": results,
        "populations": pops,
        "next": [
            {
                "t": "Write the IEEE-118 feasibility decision",
                "d": "Task m6-t2: keep IEEE-118 as a scale demonstration or move it to future work.",
            },
            {
                "t": "Write the Phase-2 milestone report",
                "d": "Tasks m6-t6 and m6-t8, from results/tables/month6_*.csv.",
            },
            {
                "t": "Update thesis Chapters 3 to 5",
                "d": "Five-seed numbers, real London households, mask versus Lagrangian (m6-t13).",
            },
            {"t": "Changelog 0.6.0, tag and back up", "d": "Task m6-t14."},
            {"t": "Hold the Phase-2 gate review", "d": "Task m6-t15, with the supervisor."},
            {"t": "Draft the workshop paper", "d": "Task m6-t11."},
            {
                "t": "Start Phase 3: federated averaging and differential privacy",
                "d": "December 2026.",
            },
        ],
        "decisions": [
            {
                "t": "Accept relative burden as the fairness metric",
                "d": "Equal-kWh burden is infeasible on this population; it stays as a reported counter-view.",
            },
            {
                "t": "Read 'Fairness-First AI in Demand Response' (IITCEE 2026)",
                "d": "It reports Jain 0.65 → 0.92; check what the index is computed over before claiming novelty.",
            },
            {
                "t": "Update the EU AI Act date to 2 December 2027",
                "d": "Proposal, review paper and Chapters 1–2 still say August 2026.",
            },
            {
                "t": "Fill in the outcomes of supervisor meetings #3 and #4",
                "d": "docs/logs/month4_log.md and month5_log.md; no notes exist.",
            },
            {
                "t": "Decide on the synthetic versus real population",
                "d": "Real London homes differ less by income than the synthetic population assumes.",
            },
        ],
        "quiz": [
            {
                "q": "Why was the Jain target moved from kWh burden to relative burden?",
                "a": [
                    "The learner could not be tuned well enough",
                    "Equal kWh burden is infeasible for any controller on this population",
                    "Relative burden always gives a higher number",
                ],
                "c": 1,
                "why": "Flexible energy differs 7-fold between clusters. Scripted policies reach at most a 9 % peak cut at Jain 0.85 on kWh, so the original region is empty for every controller.",
            },
            {
                "q": "What made the Lagrangian constraint start working in Month 5?",
                "a": [
                    "A larger multiplier learning rate",
                    "Counting violating hours instead of violation magnitudes",
                    "Adding a PID controller",
                ],
                "c": 1,
                "why": "Magnitude costs summed to about 0.03 per episode, so multipliers barely moved. Indicator costs put the error on the scale of the reward.",
            },
            {
                "q": "What does the action mask use to decide which curtailment levels are allowed?",
                "a": [
                    "The network power flow",
                    "Other households' burdens",
                    "Only the household's own burden and flexible energy",
                ],
                "c": 2,
                "why": "It checks the household's own daily curtailed share against its comfort bound, so it can run on the household's device.",
            },
            {
                "q": f"The joint agent reaches {j_viol:.3f} violating hours. What happens to peak reduction compared with the unconstrained learner?",
                "a": [
                    "It drops by about half",
                    "It stays within about half a percentage point",
                    "It doubles",
                ],
                "c": 1,
                "why": "The violations were comfort violations of low-tolerance clusters; the constrained policy takes the same reduction from clusters that still have room.",
            },
            {
                "q": "Why did training suddenly run 20 times slower in November?",
                "a": [
                    "The GPU driver failed",
                    "Windows Application Control blocked the fast power-flow library",
                    "The dataset grew",
                ],
                "c": 1,
                "why": "LightSim2Grid's native module was blocked, so every power flow fell back to a 72 ms Python solver. A built-in NumPy solver now does it in 0.2 ms.",
            },
            {
                "q": "Thermal overloads under the heat wave and N-1 outages are the same for every policy. Why?",
                "a": [
                    "The policies were not trained long enough",
                    "Residential flexibility is about 8 % of system peak and cannot relieve a 30 % overload",
                    "The thermal limits are ignored",
                ],
                "c": 1,
                "why": "This is a planning problem, not a control problem. The stress criterion is fewer comfort violations at equal peak reduction.",
            },
        ],
    }
    tpl = (REPO / "scripts" / "templates" / "test_page.html").read_text(encoding="utf-8")
    a, b = tpl.index("/*DATA*/"), tpl.index("/*END*/")
    html = tpl[:a] + json.dumps(data, ensure_ascii=False) + tpl[b + len("/*END*/") :]
    (REPO / "test.html").write_text(html, encoding="utf-8")
    print(
        "wrote",
        REPO / "test.html",
        f"({len(html) / 1024:.0f} kB, {len(results)} result rows, populations: {list(pops)})",
    )
    for k, v in pops.items():
        print(
            " ",
            k,
            "learned-policy peak cut {:.1f} %, model factor {:.2f}, learned {}".format(
                v["fullCut"], v["reboundFactor"], v["learned"]
            ),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
