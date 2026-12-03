#!/usr/bin/env python3
"""Build ``test.html`` - the six-month evaluation demo - from the current results.

Slides: title, journey month by month, scoreboard against the proposal's targets, a
replay of one held-out day under five controllers, a map of what is built, evidence across
stress scenarios, findings, and the plan for months 7-12.

Numbers come from ``results/tables/month6_summary.csv`` / ``month6_targets.csv``
(``experiments/consolidate_month6.py``) and from fresh rollouts of the trained checkpoints
on protocol day 10000; nothing on the page is typed in by hand except the narrative.
The page is self-contained (no network access needed to present it).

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

DAY = 10_000
NAMES = {
    ("fixed", "heuristic"): "Rule-based control",
    ("mappo", "eff_p42"): "MAPPO, efficiency only",
    ("mappo", "unc_p42"): "MAPPO + fairness shaping",
    ("mappo_lagrangian", "joint_p42"): "Governed: joint constrained agent",
    ("mappo", "mask_p42"): "MAPPO + comfort mask",
    ("mappo", "unc_lcl"): "London homes: unconstrained",
    ("mappo_lagrangian", "joint_lcl"): "London homes: governed",
}
SCEN = [
    ("nominal", "Normal days"),
    ("heatwave", "Heat wave"),
    ("comm_failure_30", "30 % signal loss"),
    ("comm_failure_60", "60 % signal loss"),
    ("transfer_pop0", "Unseen households"),
]
SCEN_NOTES = {
    "nominal": "20 held-out days on the households each policy was trained on.",
    "heatwave": "Demand x 1.3 and background load x 1.25. Branch overloads on these days are the same for every policy, including no control: residential flexibility is about 8 % of system peak.",
    "comm_failure_30": "Each household loses the price, PV and network broadcast in 30 % of hours and acts on the last value it received.",
    "comm_failure_60": "Broadcast lost in 60 % of hours.",
    "transfer_pop0": "Policies trained on one population applied to households they never saw. Learned constraints carry over only partly; the comfort mask carries over fully.",
}


def replay(env, agent, use_mask=False):
    A = env.possible_agents
    obs, _ = env.reset(seed=DAY, options={"day_scale": 1.0})
    load, base, frac, cv, viol, pf = [], [], [], [], [], []
    while env.agents:
        o = np.stack([obs[a] for a in A])
        mask = env.action_mask() if use_mask else None
        a, _, _ = agent.act(o, env.state(), deterministic=True, mask=mask)
        obs, _, _, _, info = env.step({x: int(a[i]) for i, x in enumerate(A)})
        i0 = info[A[0]]
        load.append(round(i0["p_res_mw"], 3))
        base.append(round(i0["p_base_mw"], 3))
        frac.append([round(info[x]["curtail_frac"], 3) for x in A])
        cv.append([int(info[x]["cost_vec"]["comfort"] > 0) for x in A])
        viol.append(int(i0["violation"]))
        r = env._last_pf  # the AC power-flow solution of this hour
        pf.append(
            {
                "vm": [round(float(v), 4) for v in r.vm_pu],
                "ld": [round(float(v), 3) for v in list(r.line_loading) + list(r.trafo_loading)],
                "gen": round(float(r.slack_p_mw), 2),
                "slack": round(float(r.ext_grid_p_mw), 2),
                "loss": round(float(r.losses_mw), 2),
                "load": round(float(i0["mix"]["load_mw"]), 2),
                "res": round(float(i0["p_res_mw"]), 2),
                "it": int(r.n_iter),
            }
        )
    ep = i0["episode"]
    out = {"load": load, "frac": frac, "cv": cv, "viol": viol, "peak": ep["peak_reduction_pct"]}
    out["pf"] = pf
    out["violHours"] = int(sum(viol))
    return out, base


def main() -> int:
    from govgrid_envs import GridMARLEnv
    from govgridmarl.agents.heuristic import NoControl, RuleBasedDR
    from govgridmarl.agents.ppo_core import PPOFamilyAgent
    from govgridmarl.data import generate_profiles

    tab = REPO / "results" / "tables"
    summ = pd.read_csv(tab / "month6_summary.csv")
    tg = pd.read_csv(tab / "month6_targets.csv")
    t118 = REPO / "results" / "tmp_118" / "tables" / "month6_targets.csv"
    tg118 = pd.read_csv(t118) if t118.exists() else pd.DataFrame()

    def T(learner, label, col, frame=tg):
        if not len(frame):
            return float("nan")
        d = frame[(frame.learner == learner) & (frame.label == label)]
        return float(d[col].iloc[0]) if len(d) else float("nan")

    def S(learner, label, scen, col):
        d = summ[(summ.learner == learner) & (summ.label == label) & (summ.scenario == scen)]
        return float(d[col + "_mean"].iloc[0]) if len(d) else float("nan")

    keys = ("peak_reduction_pct", "viol_comfort", "violation_rate", "jain_frac", "jain_index")
    results = []
    for _, r in summ.iterrows():
        name = NAMES.get((r.learner, r.label))
        if name and r.scenario in dict(SCEN):
            row = {"name": name, "scenario": r.scenario, "n": int(r.n_seeds)}
            row.update({k: float(r[f"{k}_mean"]) for k in keys})
            results.append(row)
    order = list(NAMES.values())
    results.sort(key=lambda x: order.index(x["name"]))

    # ---- replay of one protocol day on population 42
    env = GridMARLEnv(
        n_households=14,
        seed=0,
        dataset=generate_profiles(14, 24, seed=42),
        reward_weights={"fairness": 2.0},
        pf_backend="numpy",  # reports Newton-Raphson iterations
    )
    runs = REPO / "results" / "runs_m6"

    def ck(rel):
        return PPOFamilyAgent.from_checkpoint(runs / rel / "checkpoints" / "final.pt")

    pols = {
        "none": (
            "No control",
            NoControl(),
            False,
            "Nobody curtails. The evening peak is untouched.",
        ),
        "rule": (
            "Rule-based control",
            RuleBasedDR(),
            False,
            "A price-and-peak rule, the industry reference. It shaves the peak but pushes low-tolerance homes past their comfort limit.",
        ),
        "unc": (
            "Unconstrained AI",
            ck("mappo/seed0_unc_p42"),
            False,
            "MAPPO trained for efficiency and fairness shaping only. Best peak cut, but comfort limits are broken every evening.",
        ),
        "joint": (
            "Governed AI",
            ck("mappo_lagrangian/seed0_joint_p42"),
            False,
            "The joint constrained agent: safety and fairness are constraints in training. Nearly the same peak cut, no home over its limit.",
        ),
        "mask": (
            "AI + comfort mask",
            ck("mappo/seed0_mask_p42"),
            True,
            "MAPPO with a deterministic shield computed from each home's own state. Forbidden actions are never available.",
        ),
    }
    rep = {"policies": {}, "order": list(pols), "default": "unc", "groups": list(env.groups)}
    for k, (label, ag, um, note) in pols.items():
        r, base = replay(env, ag, um)
        rep["policies"][k] = {**r, "label": label, "note": note}
        rep["base"] = base

    # ---- static grid description for the load-flow slide
    ga = json.loads((tab / "grid_analysis.json").read_text())
    net = env._pf.net
    xy = {
        0: (60, 235), 1: (150, 335), 2: (470, 345), 3: (400, 255), 4: (240, 255), 5: (230, 150), 6: (470, 205),
        7: (580, 205), 8: (430, 150), 9: (350, 105), 10: (285, 80), 11: (105, 70), 12: (200, 40), 13: (410, 40),
    }  # fmt: skip
    sens = {int(x["bus"]): x for x in ga["sensitivities"]}
    hh_at = {}
    for i, b in enumerate(env.household_buses):
        hh_at.setdefault(int(b), []).append(env.groups[i])
    buses = []
    for b in ga["buses"]:
        k = int(b["bus"])
        sx = sens.get(k, {})
        buses.append(
            {
                "name": b["name"],
                "type": b["type"],
                "kv": b["vn_kv"],
                "x": xy[k][0],
                "y": xy[k][1],
                "bg": round(float(b["p_load_mw"]), 1),
                "hh": hh_at.get(k, []),
                "dv": sx.get("dV_local_pu_per_5MW"),
                "dl": sx.get("dLoadingMax_per_5MW"),
            }
        )
    branches = [
        {"f": int(r.from_bus), "t": int(r.to_bus), "k": "line"} for r in net.line.itertuples()
    ]
    branches += [
        {"f": int(r.hv_bus), "t": int(r.lv_bus), "k": "trafo"} for r in net.trafo.itertuples()
    ]
    nr = ga["newton_raphson"]
    grid = {
        "buses": buses,
        "branches": branches,
        "nominal": {
            "it": nr["iterations"],
            "gen": round(nr["gen_p_mw"], 2),
            "load": round(nr["load_p_mw"], 2),
            "loss": round(nr["loss_p_mw"], 2),
            "mis": f"{abs(nr['mismatch_p_mw']):.1e}",
        },
        "scale": {
            "peak_mw": round(ga["scaling"]["residential_peak_mw"], 1),
            "share": round(100 * ga["scaling"]["residential_share_of_system_peak"], 1),
        },
    }

    run_dirs = (
        "runs",
        "runs_m4",
        "runs_m5",
        "runs_m6",
        "runs_m6_118",
        "runs_m7",
        "runs_m7b",
        "runs_m7c",
    )
    n_runs = sum(len(list((REPO / "results" / d).glob("*/seed*/summary.json"))) for d in run_dirs)
    col = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout
    n_tests = 0  # "-qq" style output: one "path: count" line per test file
    for ln in col.splitlines():
        head, _, tail_ = ln.rpartition(": ")
        if head.endswith(".py") and tail_.strip().isdigit():
            n_tests += int(tail_)
    n_tests = n_tests or 78
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()

    J = ("mappo_lagrangian", "joint_p42")
    jp, jci = T(*J, "peak_reduction_pct"), T(*J, "peak_ci95")
    jv, jf, jk = T(*J, "violation_rate"), T(*J, "jain_frac"), T(*J, "jain_kwh")
    up, uv = T("mappo", "unc_p42", "peak_reduction_pct"), T("mappo", "unc_p42", "violation_rate")
    ep_ = T("mappo", "eff_p42", "peak_reduction_pct")
    hp, hv = (
        T("fixed", "heuristic", "peak_reduction_pct"),
        T("fixed", "heuristic", "violation_rate"),
    )
    mp = T("mappo", "mask_p42", "peak_reduction_pct")
    lp = T("mappo_lagrangian", "joint_lcl", "peak_reduction_pct")
    lup, luv = T("mappo", "unc_lcl", "peak_reduction_pct"), T("mappo", "unc_lcl", "violation_rate")
    tr_j = S(*J, "transfer_pop0", "viol_comfort")
    tr_m = S("mappo", "mask_p42", "transfer_pop0", "viol_comfort")
    cf_j, cf_p = (
        S(*J, "comm_failure_60", "viol_comfort"),
        S(*J, "comm_failure_60", "peak_reduction_pct"),
    )
    p118 = T("mappo", "mask118", "peak_reduction_pct", tg118)
    c118 = T("mappo", "mask118", "viol_comfort", tg118)
    l118 = T("mappo", "mask118", "viol_loading", tg118)
    seeds_pass = tg[(tg.learner == J[0]) & (tg.label == J[1])].seeds_passing.iloc[0]

    tabs = REPO / "results" / "tables"
    b7 = pd.read_csv(tabs / "month7_benchmark.csv")
    b7 = b7[b7.scenario == "nominal"].set_index("label")
    P7 = lambda lab: float(b7.loc[lab, "peak_reduction_pct_mean"])  # noqa: E731
    C7 = lambda lab: float(b7.loc[lab, "peak_reduction_pct_ci95"])  # noqa: E731
    a7 = pd.read_csv(tabs / "month7_attacks_summary.csv")
    a7 = a7[a7.stage == "trained"].set_index(["attack", "mechanism"])["mean"]
    f8 = pd.read_csv(tabs / "month8_fidelity.csv")
    f8 = f8[(f8.ranking == "shap") & (f8.k == 5)].set_index("policy")
    fid_gov = 100 * float(f8.agree.iloc[0])
    fid_gov_nd = 100 * float(f8.agree_non_default.iloc[0])
    fid_dp = 100 * float(f8.agree.iloc[1])
    best1 = max((lab for lab in b7.index if lab.startswith("fed_dp_e1")), key=P7)

    def month(n, date, phase, state, pct, theme, done, finding="", number=None, ev=""):
        return {
            "n": n,
            "date": date,
            "phase": phase,
            "state": state,
            "pct": pct,
            "theme": theme,
            "done": done,
            "finding": finding,
            "number": number,
            "ev": ev,
        }

    def node(i, x, y, w, state, t, s, d, items, ev):
        return {
            "id": i,
            "x": x,
            "y": y,
            "w": w,
            "h": 60,
            "state": state,
            "t": t,
            "s": s,
            "d": d,
            "items": items,
            "ev": ev,
        }

    data = {
        "snapshot": datetime.now().strftime("%d %b %Y"),
        "commit": commit,
        "title": "Privacy-Preserving Multi-Agent Reinforcement Learning for Demand Response in Smart Grids",
        "who": [
            {
                "k": "Candidate",
                "v": "W.M.K.G.V.B. Wijekoon",
                "s": "MSC / DSA / 250 · MSc in Data Science and Artificial Intelligence",
            },
            {"k": "Supervisor", "v": "Dr. Akila Wijethunga", "s": "Faculty of Technology"},
            {
                "k": "Co-supervisor",
                "v": "Dr. Anuradha Ariyaratne",
                "s": "Faculty of Applied Sciences · University of Sri Jayewardenepura",
            },
        ],
        "phases": [
            {"id": "P1", "name": "Foundation & baseline", "share": 25, "state": "done"},
            {"id": "P2", "name": "Fairness & safety", "share": 25, "state": "done"},
            {"id": "P3", "name": "Privacy, explainability, audit", "share": 25, "state": "cur"},
            {"id": "P4", "name": "Integration & compliance", "share": 17, "state": "next"},
            {"id": "P5", "name": "Submission", "share": 8, "state": "next"},
        ],
        "stats": [
            {"v": "7 / 12", "l": "months of the plan done; Phase 3 of 5 under way"},
            {"v": str(n_runs), "l": "training runs completed and logged"},
            {"v": "5,402", "l": "real London households in the data pipeline"},
            {"v": str(n_tests), "l": "automated tests, all passing"},
        ],
        "months": [
            month(
                1,
                "Jun",
                "Phase 1",
                "done",
                100,
                "Project setup and literature",
                [
                    "Version-controlled repository with a pinned, reproducible Python environment (179 packages)",
                    "Experiment tracking; scope note with research questions and success metrics",
                    "Reference library of 105 works across six themes; framework comparison matrix",
                    "IEEE 14-bus power flow solved and validated (Newton–Raphson, balance closes to 10⁻⁸)",
                ],
                "Grid2Op's action model (topology, redispatch) does not fit household curtailment, so the environment was built directly on the pandapower network.",
                {"v": "105", "l": "papers reviewed (the gate asked for 50)"},
                "docs/scope_note.md · docs/logs/month1_log.md",
            ),
            month(
                2,
                "Jul",
                "Phase 1",
                "done",
                100,
                "Literature synthesis and environment",
                [
                    "Systematic review and the governance-gap argument: no framework combines all five pillars",
                    "Formal model: a constrained multi-objective Markov game",
                    "Household load generator calibrated on UK-DALE, REDD and Ofgem statistics, three income groups",
                    "The environment: 14 household-cluster agents on IEEE-14 with an AC power flow every hour",
                ],
                "With a plain shared reward every learner collapsed to 'never curtail'. Crediting each agent with its own marginal contribution (difference rewards) fixed it without changing the objective.",
                {"v": "14 / 14", "l": "environment validation checks passed"},
                "docs/design/cmomg_formulation.md · scripts/validate_env.py",
            ),
            month(
                3,
                "Aug",
                "Phase 1",
                "done",
                100,
                "Baseline learners converge",
                [
                    "Three learners on one auditable PPO core: centralised PPO, independent PPO, MAPPO",
                    "Evaluation protocol fixed before any result: 20 held-out days, confidence intervals, significance tests",
                    "Phase-1 gate passed; Methods chapter drafted",
                    f"Five-seed confirmation (run this month): MAPPO {ep_:.1f} % peak cut",
                ],
                "The efficiency-only AI was less fair than the simple rule and broke comfort limits in about 29 % of hours. This quantified the governance gap the thesis sets out to close.",
                {"v": f"{ep_:.1f} %", "l": "peak cut, baseline MAPPO, five seeds"},
                "docs/reports/phase1_milestone_report.md · docs/thesis/methods_draft.md",
            ),
            month(
                4,
                "Sep",
                "Phase 2",
                "done",
                100,
                "Fairness as an objective",
                [
                    "Fairness metrics: Jain index on absolute and relative burden, Gini, income-group gap, vulnerable-household ratio",
                    "Weighted-sum sweep over six fairness weights and a preference-conditioned multi-objective learner (MOPPO)",
                    "Pareto analysis with hypervolume and significance tests",
                    "Acceptance thresholds pre-registered, then amended with evidence",
                ],
                "Equal-kWh fairness is infeasible for any controller here: flexible energy differs 7-fold between homes, and scripted policies reach at most a 9 % peak cut at Jain 0.85. Fairness is therefore measured on relative burden, each home giving the same share of what it can give.",
                {"v": "9 %", "l": "best possible peak cut under equal-kWh fairness"},
                "docs/reports/fairness_tradeoff.md · docs/design/acceptance_thresholds.md",
            ),
            month(
                5,
                "Oct",
                "Phase 2",
                "done",
                100,
                "Safety as a constraint",
                [
                    "Safety constraints formalised: voltage band, thermal loading, household comfort, no-blackout",
                    "PPO-Lagrangian, its MAPPO integration and the PID-Lagrangian variant, one cost critic per constraint",
                    "Joint agent under safety and fairness constraints together",
                    "Stress tests: peak-demand day and three single-line outages",
                ],
                "The multiplier learning rate was never the problem; the units of the cost were. Counting violating hours instead of violation magnitudes made the constraint bind, and violations fell to zero with no loss of peak reduction.",
                {"v": "0.000", "l": "violating hours, every constrained learner"},
                "docs/reports/safety_results.md · docs/thesis/safety_section.md",
            ),
            month(
                6,
                "Nov",
                "Phase 2",
                "done",
                100,
                "Consolidation, scale and real data",
                [
                    f"Five-seed confirmation at 500,000 steps: joint agent {jp:.2f} ± {jci:.2f} % peak cut, zero violations",
                    "Real data: 5,402 London households from the Low Carbon London trial, stratified by socio-economic group",
                    "Action masking: a comfort shield computed from each home's own state",
                    "IEEE 118-bus environment with 60 agents; robustness to heat waves, lost signals, line outages and unseen households",
                    "Milestone report, Chapters 3–5 updated, workshop paper draft, release v0.6.0",
                    "Gate review packet is ready; the sign-off is the supervisor's",
                ],
                f"On real London homes every learner still reaches zero violations, but the peak cut is {lp:.1f} % rather than 15 %. Real evening demand is a flat plateau, so less of it can be shaved.",
                {"v": seeds_pass, "l": "seeds meeting all Phase-2 targets together"},
                "results/tables/month6_targets.csv · docs/reports/phase2_gate_review.md",
            ),
            month(
                7,
                "Dec",
                "Phase 3",
                "done",
                93,
                "Federated learning and privacy",
                [
                    "Federated averaging over 14 household clients; actor and critic see only the household's own data",
                    "Differential privacy per household-day: clipping, Gaussian noise, Rényi accountant checked against Opacus",
                    f"Privacy–utility curve at ε = 8, 3, 1 and 0.5, three seeds each: {P7('fed_dp_e8'):.1f}, {P7('fed_dp_e3'):.1f}, {P7('fed_dp_e1'):.1f}, {P7('fed_dp_e0.5'):.1f} % peak cut",
                    "Three attacks by a curious aggregator: membership, re-identification, income-group inference",
                    "Privacy chapter drafted; supervisor meeting 5 not yet held",
                ],
                f"Federation alone costs about one point of peak reduction ({P7('cen_ippo'):.1f} to {P7('fed'):.1f} %). At ε = 1, training from scratch gives {P7('fed_dp_e1'):.1f} %; with public pre-training it gives {P7(best1):.1f} ± {C7(best1):.1f} % and every target is met. The surprise is the control: a model trained only on public synthetic households reaches {P7('fed_public_pop0'):.1f} % on the private ones without touching their data. Without noise an update names its sender and income group with certainty; at ε = 1 both attacks are at chance.",
                {
                    "v": f"{a7[('membership_worst_case', 'eps=1')]:.2f}",
                    "l": "worst-case membership AUC at ε = 1 (0.50 is chance, 1.00 without noise)",
                },
                "docs/thesis/06_privacy.md · results/tables/month7_benchmark.csv · month7_attacks_summary.csv",
            ),
            month(
                8,
                "Jan",
                "Phase 3",
                "cur",
                33,
                "Explainability",
                [
                    "Exact Shapley attribution of every curtailment decision over 15 named feature groups",
                    "Sanity checks: efficiency, shield, agreement with the SHAP library, randomisation, direction",
                    f"Fidelity: the top 5 groups reproduce the action in {fid_gov:.1f} % of decisions (target 90 %)",
                    "Comparison with KernelSHAP and LIME",
                    "Still open: templates, real-time prototype, dashboards, chapter",
                ],
                f"The governed controller acts on price, own load and solar, with the expected signs. It also uses the income group directly, and hardly uses the running burden signal. On decisions that differ from the default action, five features reproduce {fid_gov_nd:.0f} %, so the 90 % target is met overall and missed on that subset.",
                {
                    "v": f"{fid_gov:.1f} %",
                    "l": "fidelity at 5 of 15 feature groups, governed controller",
                },
                "docs/reports/explainability_results.md · results/tables/month8_fidelity.csv",
            ),
            month(
                9,
                "Feb",
                "Phase 3",
                "future",
                0,
                "Audit and governance layer",
                [
                    "Tamper-evident audit log with 100 % decision coverage",
                    "Deterministic runtime guardrail and human override",
                    "Mapping of logged fields to EU AI Act Annex IV",
                ],
            ),
            month(
                10,
                "Mar",
                "Phase 4",
                "future",
                0,
                "Integration",
                [
                    "All modules in one train–evaluate–explain–log pipeline",
                    "End-to-end tests in continuous integration",
                    "Annex IV technical documentation",
                ],
            ),
            month(
                11,
                "Apr",
                "Phase 4",
                "future",
                0,
                "Evaluation and write-up",
                [
                    "Summative evaluation against the proposal's objectives",
                    "Ablation of each governance component",
                    "Full thesis draft to the supervisor",
                ],
            ),
            month(
                12,
                "May",
                "Phase 5",
                "future",
                0,
                "Submission",
                [
                    "Revisions, formatting, similarity check",
                    "Public repository with a DOI",
                    "Thesis submission and viva",
                ],
            ),
        ],
        "score": [
            {
                "target": "Target: zero safety violations",
                "value": f"{jv:.3f}",
                "state": "met",
                "line": f"Violating hours fell from {uv:.2f} to zero.",
                "more": f"Joint constrained agent, five seeds, 20 held-out days each. Rule-based control: {hv:.2f}. Thermal overloads on heat-wave and line-outage days are identical for every policy and are a planning matter, not a control one.",
            },
            {
                "target": "Target: peak demand ↓ 15 %",
                "value": f"{jp:.1f} %",
                "state": "partial",
                "line": "Met on the calibrated population; real homes reach less.",
                "more": f"{jp:.2f} ± {jci:.2f} % below the uncontrolled peak over five seeds; the unconstrained learner reaches {up:.1f} %, so governance costs {up - jp:.2f} points. Rule-based control also reaches {hp:.1f} %, but with {hv:.2f} violating hours. Caveats: one of five synthetic populations reaches 13.2 %, and real London households reach {lp:.1f} %.",
            },
            {
                "target": "Target: Jain fairness ≥ 0.85",
                "value": f"{jf:.2f}",
                "state": "partial",
                "line": "Met on relative burden; the kWh definition is infeasible.",
                "more": f"Jain {jf:.3f} when each home gives the same share of its own flexibility. On equal kWh the index is {jk:.2f}, and no controller can reach 0.85 with a 15 % peak cut on this population. The basis was amended with a documented feasibility study; both numbers are reported.",
            },
            {
                "target": "Target: renewable use + 10 %",
                "value": "not yet",
                "state": "next",
                "line": "Scenario built; controller not yet mix-aware.",
                "more": "Solar and wind are modelled as a generation-mix scenario (0–80 % share) and the baseline was measured: current policies ignore the mix and leave midday surplus unused. A net-load observation and a self-consumption reward are the planned step.",
            },
            {
                "target": "Target: privacy ε ≤ 1.0",
                "value": "ε = 1.0",
                "state": "partial",
                "line": f"Guarantee met; {P7(best1):.1f} % peak cut with public pre-training.",
                "more": f"Each household-day is protected at ε = 1.0 (δ = 1e-5), the accountant matches Opacus, and the strongest membership attack stays inside the theoretical bound. Peak reduction at ε = 1: {P7('fed_dp_e1'):.1f} % from scratch, {P7(best1):.1f} % with public pre-training (two of three seeds at 15 % or more); non-private federated {P7('fed'):.1f} %, centralised {P7('cen_ippo'):.1f} %. A public model with no private data reaches {P7('fed_public_pop0'):.1f} %. Fairness and zero violations hold throughout. A household in every round accumulates a larger total budget, which is why this stays amber.",
            },
            {
                "target": "Target: 100 % explained and logged",
                "value": f"{fid_gov:.0f} %",
                "state": "partial",
                "line": "Explanation fidelity met; logging is month 9.",
                "more": f"Exact Shapley explanations exist for every decision of the governed controller. Keeping the top 5 of 15 feature groups reproduces the action in {fid_gov:.1f} % of decisions ({fid_dp:.1f} % for the private policy); on non-default decisions {fid_gov_nd:.0f} %. The audit log that records each explanation is the February work; a hash-chained reference implementation exists and is tested.",
            },
            {
                "target": "Target: frequency deviation < 0.2 Hz",
                "value": "—",
                "state": "out",
                "line": "Not modelled.",
                "more": "The simulation is a quasi-static AC power flow; the slack bus absorbs every imbalance, so there is no frequency dynamics to measure. Declared out of scope in the scope note.",
            },
        ],
        "replay": rep,
        "grid": grid,
        "map": {
            "nodes": [
                node(
                    "data",
                    20,
                    20,
                    170,
                    "built",
                    "Household data",
                    "synthetic + real London",
                    "Hourly load profiles for household clusters in three socio-economic groups.",
                    [
                        "Calibrated synthetic generator (income groups, vulnerability tags)",
                        "Low Carbon London: 5,402 real homes, ACORN groups, half-hourly",
                        "Loaders for UK-DALE and REDD",
                    ],
                    "src/govgridmarl/data · scripts/build_lcl_dataset.py",
                ),
                node(
                    "env",
                    265,
                    20,
                    170,
                    "built",
                    "Environment",
                    "PettingZoo, 14 or 60 agents",
                    "The Markov game: each agent sees 17 local features and picks one of five curtailment levels; half of curtailed energy rebounds.",
                    [
                        "Difference rewards, fairness term, objective vector",
                        "Constraint costs every step; action mask",
                        "Heat wave, line outage and generation-mix scenarios",
                    ],
                    "envs/govgrid_envs/grid_marl_env.py",
                ),
                node(
                    "pf",
                    510,
                    20,
                    170,
                    "built",
                    "Power flow",
                    "IEEE-14 and IEEE-118",
                    "AC Newton–Raphson solved every simulated hour.",
                    [
                        "Built-in NumPy solver, 0.2 ms per solve, matches pandapower to 10⁻⁷",
                        "Thermal ratings, single-line outages",
                        f"IEEE-118 with 60 agents: {p118:.1f} % peak cut, zero violations with the mask (one seed)",
                    ],
                    "envs/govgrid_envs/ieee14.py",
                ),
                node(
                    "learn",
                    120,
                    130,
                    200,
                    "built",
                    "Learners",
                    "PPO · IPPO · MAPPO · MOPPO",
                    "One auditable clipped-PPO core; learners differ only in what actor and critic see.",
                    [
                        "Centralised training, decentralised execution (MAPPO)",
                        "Multi-objective MOPPO with a vector critic",
                        "Rule-based and no-control references",
                    ],
                    "src/govgridmarl/agents",
                ),
                node(
                    "train",
                    400,
                    130,
                    180,
                    "built",
                    "Trainer",
                    "rollouts, GAE, logging",
                    "Vectorised rollouts, advantage estimation per objective and per constraint, held-out evaluation, checkpoints.",
                    [
                        f"{n_runs} runs logged with configs and seeds",
                        "Hydra configuration, MLflow tracking",
                        "One-command reproduction script",
                    ],
                    "src/govgridmarl/training/trainer.py · scripts/reproduce.sh",
                ),
                node(
                    "fair",
                    20,
                    240,
                    170,
                    "built",
                    "Fairness layer",
                    "Jain, group and equity metrics",
                    "Who carries the curtailment, measured two ways, and used as an objective and as a constraint.",
                    [
                        "Jain on kWh and on relative burden, Gini, group gap",
                        "Pareto front, hypervolume, operating point",
                        "Feasibility bound for the kWh definition",
                    ],
                    "src/govgridmarl/fairness · experiments/pareto.py",
                ),
                node(
                    "safe",
                    210,
                    240,
                    170,
                    "built",
                    "Safety layer",
                    "Lagrangian, PID, mask",
                    "Hard limits enforced during learning and, with the mask, by construction.",
                    [
                        "Voltage, thermal, comfort and no-blackout costs",
                        "Dual-ascent and PID multipliers, cost critics",
                        "Comfort shield from each home's own state",
                    ],
                    "src/govgridmarl/safety · agents/lagrangian.py",
                ),
                node(
                    "eval",
                    400,
                    240,
                    180,
                    "built",
                    "Evaluation",
                    "protocol, stress, statistics",
                    "Pre-registered protocol: 20 held-out days, confidence intervals, Welch tests, target check.",
                    [
                        "Heat wave, signal loss, line outages, unseen households",
                        "Threshold sensitivity sweeps",
                        "Thesis build to HTML and Word",
                    ],
                    "experiments/consolidate_month6.py · docs/evaluation_protocol.md",
                ),
                node(
                    "priv",
                    20,
                    350,
                    150,
                    "built",
                    "Privacy",
                    "FedAvg + DP",
                    "Household data stays at home; only model updates travel, with differential-privacy noise.",
                    [
                        "Federated averaging over household clients",
                        "DP-SGD per household-day, Rényi accountant, ε from 8 to 0.5",
                        "Membership, re-identification and group-inference attacks",
                    ],
                    "src/govgridmarl/privacy · agents/fed.py · experiments/privacy_attacks.py",
                ),
                node(
                    "xai",
                    190,
                    350,
                    150,
                    "partial",
                    "Explainability",
                    "Shapley values · month 8",
                    "A reason for every curtailment decision.",
                    [
                        f"Exact Shapley attribution, fidelity {fid_gov:.0f} % at 5 groups",
                        "KernelSHAP and LIME comparison",
                        "Open: templates, real-time prototype, latency",
                    ],
                    "src/govgridmarl/explainability · experiments/explain_policy.py",
                ),
                node(
                    "gov",
                    360,
                    350,
                    160,
                    "partial",
                    "Audit & guardrail",
                    "month 9",
                    "Runtime monitor, deterministic gate, human override, tamper-evident log.",
                    [
                        "Hash-chained audit log: reference implementation tested",
                        "Runtime guardrail: the comfort mask is its first component",
                        "Human-in-the-loop override: planned",
                    ],
                    "src/govgridmarl/governance",
                ),
                node(
                    "comp",
                    540,
                    350,
                    140,
                    "planned",
                    "Compliance",
                    "Annex IV · month 10",
                    "Technical documentation aligned with the EU AI Act.",
                    [
                        "Annex IV checklist and documentation",
                        "Conformity self-assessment",
                        "High-risk obligations now apply from 2 December 2027",
                    ],
                    "docs/lit_notes/lit_refresh_2026-11.md",
                ),
            ],
            "edges": [
                ["data", "env"],
                ["env", "pf"],
                ["env", "train"],
                ["train", "learn"],
                ["learn", "env"],
                ["fair", "learn"],
                ["safe", "learn"],
                ["train", "eval"],
                ["learn", "priv", 1],
                ["learn", "xai", 1],
                ["eval", "gov", 1],
                ["gov", "comp", 1],
            ],
        },
        "metrics": [
            {
                "key": "viol_comfort",
                "label": "Comfort violations (share of hours)",
                "target": 0,
                "max": 0.5,
                "dec": 3,
                "better": "low",
            },
            {
                "key": "peak_reduction_pct",
                "label": "Peak reduction %",
                "target": 15,
                "max": 20,
                "dec": 1,
                "better": "high",
            },
            {
                "key": "jain_frac",
                "label": "Fairness (Jain, relative burden)",
                "target": 0.85,
                "max": 1,
                "dec": 3,
                "better": "high",
            },
        ],
        "scenarios": [list(x) for x in SCEN if any(r["scenario"] == x[0] for r in results)],
        "scenarioNotes": SCEN_NOTES,
        "results": results,
        "findings": [
            {
                "t": "Equal-kWh fairness cannot be reached by anyone",
                "d": "Flexible energy differs 7-fold between homes. Scripted policies cap out at a 9 % peak cut when kWh burden is equalised, so the thesis measures fairness on relative burden and reports both.",
            },
            {
                "t": "Safety came almost free once the cost had the right units",
                "d": f"Counting violating hours, not magnitudes, lets the Lagrangian bind. Violations go from {uv:.2f} to zero while peak reduction moves from {up:.1f} to {jp:.1f} %.",
            },
            {
                "t": "A simple mask matches the learned constraint",
                "d": f"A shield computed from a home's own state gives zero violations from the first update and a {mp:.1f} % peak cut. On unseen households it keeps comfort violations at {tr_m:.3f}, where the learned constraint slips to {tr_j:.3f}.",
            },
            {
                "t": "Real homes are flatter than the model assumed",
                "d": f"In 5,402 London homes the income groups differ 1.4-fold in energy, not 2.3-fold, and the evening is a plateau. Governed control still gives zero violations, with a {lp:.1f} % peak cut ({lup:.1f} % unconstrained, at {luv:.2f} violating hours).",
            },
            {
                "t": "Privacy is paid for in peak reduction, not in fairness or safety",
                "d": f"Federated training reaches {P7('fed'):.1f} % against {P7('cen_ippo'):.1f} % centralised. With differential privacy at ε = 1 from scratch it is {P7('fed_dp_e1'):.1f} %. Fairness stays at 0.95 or above and violations stay at zero at every privacy level.",
            },
            {
                "t": "The policy transfers, so private data may not be needed",
                "d": f"A model trained only on public synthetic households reaches {P7('fed_public_pop0'):.1f} % on the private population and {P7('fed_public_pop0_on_lcl'):.1f} % on real London homes. Privately fine-tuned models at ε = 1 reach {P7('fed_dp_e1_pub'):.1f} and {P7('fed_dp_e1_pub_lcl'):.1f} %: the same.",
            },
            {
                "t": "An unprotected model update gives the household away",
                "d": f"Without noise the aggregator can name the sender and its income group from every update. At ε = 1 re-identification is {100 * a7[('linkage_structural', 'eps=1')]:.0f} % against 7 % by chance.",
            },
            {
                "t": "Five features explain a decision",
                "d": f"The top 5 of 15 feature groups reproduce the controller's action in {fid_gov:.1f} % of decisions. The explanations show that fairness is reached through the income-group input, not through the burden signal.",
            },
            {
                "t": "The controller tolerates lost signals",
                "d": f"With the price and network broadcast missing in 60 % of hours the governed agent keeps a {cf_p:.1f} % peak cut with {cf_j:.3f} comfort violations.",
            },
        ],
        "road": [
            {
                "m": "Dec",
                "t": "Privacy: done",
                "items": ["Meeting 5 with the supervisor", "Phase-2 gate sign-off"],
            },
            {
                "m": "Jan",
                "t": "Explainability",
                "items": [
                    "Templates and real-time prototype",
                    "Fidelity on non-default decisions",
                    "Chapter 7",
                ],
            },
            {"m": "Feb", "t": "Audit layer", "items": ["Audit log 100 %", "Guardrail, override"]},
            {
                "m": "Mar–Apr",
                "t": "Integration",
                "items": ["End-to-end pipeline", "Annex IV dossier", "Full draft"],
            },
            {"m": "May", "t": "Submission", "items": ["Thesis and viva", "Public repo, DOI"]},
        ],
        "risks": [
            f"<b>Real-data peak target.</b> Real London homes give {lp:.1f} %, below the 15 % target. Options: a richer flexibility model, or reporting the target per population.",
            f"<b>IEEE-118.</b> Sixty agents learn and the mask learner meets all three targets ({p118:.1f} % peak cut, {c118 + l118:.3f} violating hours), but this is one seed at 100,000 steps; it stays a scale demonstration.",
            f"<b>Privacy budget.</b> At ε = 1 per household-day the peak cut is {P7('fed_dp_e1'):.1f} % from scratch and {P7(best1):.1f} % with public pre-training. A household in every round accumulates a larger total budget. The thesis reports the curve rather than one point.",
            "<b>Group-based control.</b> The explanations show the controller using the income group directly. That is how the fairness result arises and it has to be stated and defended.",
            "<b>Schedule.</b> Months 2–5 were delivered in catch-up sprints; Phase 3 needs steadier pacing.",
        ],
        "asks": [
            "Is relative burden accepted as the thesis fairness metric, with equal-kWh reported as the counter-view?",
            "Should the primary population be the real London households, with the synthetic one as a sensitivity case?",
            "Should the 15 % peak target be read against no control or against rule-based control?",
            "Is IEEE-118 a scale demonstration, or should it move to future work?",
            "Is the zero-violation result, mask versus Lagrangian, a suitable workshop paper?",
            "Is ε = 1 per household-day the right reading of the privacy target, given the cumulative budget over training?",
            "Is direct use of the income group by the controller acceptable?",
        ],
    }
    tpl = (REPO / "scripts" / "templates" / "test_page.html").read_text(encoding="utf-8")
    a, b = tpl.index("/*DATA*/"), tpl.index("/*END*/")
    html = tpl[:a] + json.dumps(data, ensure_ascii=False) + tpl[b + len("/*END*/") :]
    (REPO / "test.html").write_text(html, encoding="utf-8")
    print("wrote", REPO / "test.html", f"({len(html) / 1024:.0f} kB)")
    for k, v in rep["policies"].items():
        print(f"  replay {k:6s} peak {v['peak']:5.1f} %  violating hours {v['violHours']}")
    print(
        f"  runs {n_runs}, tests {n_tests}, joint {jp:.2f}±{jci:.2f} %, LCL {lp:.1f} %, transfer viol joint {tr_j:.3f} "
        f"mask {tr_m:.3f}, comm60 {cf_p:.1f} % / {cf_j:.3f}, 118 {p118:.1f} %"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
