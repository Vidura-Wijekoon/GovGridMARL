# GovGridMARL — current stage

**Snapshot:** 14 Nov 2026, 17:25, updated 22:45 · repo v0.5.0 + Month 6 work in progress · last commit `7d14fa3`

**Thesis:** *Privacy-Preserving Multi-Agent Reinforcement Learning for Demand Response in Smart Grids* · W.M.K.G.V.B. Wijekoon (MSC/DSA/250) · Supervisor Dr. Akila Wijethunga · Co-supervisor Dr. Anuradha Ariyaratne · University of Sri Jayewardenepura

## Update — 14 Nov 2026, 22:45: the IEEE-14 experiments are finished and evaluated

All 50 IEEE-14 runs completed and were scored by `experiments/consolidate_month6.py` (tables `results/tables/month6_*.csv`, figures `results/figures/month6_*.png`). Only the three IEEE-118 runs are still training. Sections 3 and 4 below show the 17:25 snapshot; this block supersedes them. An interactive version of this file is `test.html`.

| Configuration (population 42, 20 protocol days) | Seeds | Peak cut % | Jain (relative) | Violating hours | All three targets |
|---|---:|---:|---:|---:|---|
| Rule-based control | – | 15.0 | 0.997 | 0.290 | no |
| MAPPO, efficiency only (Phase 1) | 5 | 15.60 ± 0.09 | 0.977 | 0.292 | no |
| MAPPO + fairness shaping | 5 | 15.60 ± 0.05 | 0.987 | 0.296 | no |
| **Joint Lagrangian (safety + fairness)** | 5 | **15.24 ± 0.07** | 0.969 | **0.000** | **yes, 5 of 5 seeds** |
| MAPPO + comfort mask | 3 | 15.47 ± 0.44 | 0.975 | 0.000 | yes, 3 of 3 |
| Joint Lagrangian + mask | 3 | 15.41 ± 0.27 | 0.971 | 0.000 | yes, 3 of 3 |

* **The Phase-2 targets are met together on five seeds.** Zero violations cost 0.36 percentage points of peak reduction.
* **Across five synthetic populations** the joint agent passes on four; population 0 reaches 13.2 %, the same as the unconstrained baseline there.
* **On real London households** every learner reaches zero violations, but the peak cut is 11.2–11.9 %. Real evening demand is a flat plateau, so less of it can be shaved. This is a finding to discuss, not a bug.
* **The action mask** gives the same safety as the Lagrangian with no training cost; applied to the rule-based policy it removes all violations but lowers its peak cut from 15.0 to 13.5 %.

Month 6 status now: t1 running (IEEE-118), t3, t4, t5, t7, t10 done, t2 and t6 need their write-ups, t8, t11–t15 not started.

## 1. Where the project stands

**Phase 2 of 5, Month 6 of 12 (Nov 2026: consolidation and scale test).** Months 1–5 are complete and committed. Month 6 is about half done: the code, data and research items are finished; the long training runs are still executing on the laptop and their evaluation and write-up are the open part.

| Phase | Window | Status |
|---|---|---|
| P1 Foundation & baseline | Jun–Aug | Done. Gate passed. |
| **P2 Fairness & safety** | Sep–Nov | Months 4–5 done. **Month 6 in progress.** Gate review due end of November. |
| P3 Privacy, explainability, audit | Dec–Feb | Not started (stubs only). |
| P4 Integration & compliance | Mar–Apr | Not started. |
| P5 Submission | May 2027 | Not started. |

Progress on the 180-task plan: 75 tasks done (Months 1–5), plus Month 6 as listed in section 3.

## 2. Results that hold today

| Question | Answer | Evidence |
|---|---|---|
| Does the baseline work? | MAPPO cuts the evening peak by 15.6 % (± 0.05, five seeds, 500k steps) against 15.0 % for rule-based control on the same households. | `results/runs_m6/mappo/seed*_unc_p42` |
| Is it fair? | Burden is shared in proportion to each home's flexibility (Jain 0.95–0.99 on relative burden). Equal-kWh burden is infeasible on this population: at most 9 % peak cut at Jain 0.85. The gate basis was amended accordingly. | `docs/design/acceptance_thresholds.md` |
| Is it safe? | Unconstrained learners violate comfort limits in 25–30 % of hours. Lagrangian learners with indicator costs reach **zero violations with no loss of peak reduction**. | `docs/reports/safety_results.md` |
| Joint Phase-2 target | Fairness and safety met everywhere. Peak ≥ 15 % met on 2 of 3 household populations in October; the five-seed confirmation is running now. | `results/tables/phase2_targets.csv` |
| Does a multi-objective learner help? | MOPPO reproduces the trade-off front with one model but ignores its preference input. Recorded as a limitation. | `docs/reports/fairness_tradeoff.md` |

## 3. Month 6 task status (14 Nov)

| Task | Status | Notes |
|---|---|---|
| m6-t1 IEEE-118 scale-up | Code done, **runs queued** | 60 agents on case118; nominal day feasible (max loading 0.95); 13 ms per step; action masking implemented |
| m6-t2 IEEE-118 feasibility | **Pending** the 118 runs | Decision note to write once the runs finish |
| m6-t3 Larger / contingency cases | Evaluator done, **pending runs** | Heat wave, N-1, communication failures, unseen households |
| m6-t4 Robustness across profiles & seeds | **Running** | Five seeds, five synthetic populations, real London households |
| m6-t5 Threshold sensitivity | Evaluator done, **pending runs** | Comfort tolerance and thermal rating sweeps |
| m6-t6 Consolidate Phase-2 results | **Pending** | `experiments/consolidate_month6.py` is ready |
| m6-t7 Reproducibility scripts | Done | `scripts/reproduce.sh`, `make reproduce` |
| m6-t8 Phase-2 milestone report | Not started | |
| m6-t9 Code review & refactor | Partly done | Vectorised observations, backend refactor |
| m6-t10 Literature refresh | Done | `docs/lit_notes/lit_refresh_2026-11.md` |
| m6-t11 Workshop paper draft | Not started | |
| m6-t12 Submission prep (optional) | Not started | |
| m6-t13 Update Methods + Results chapters | Not started | |
| m6-t14 Back up & tag release | Not started | |
| m6-t15 Phase-2 gate review | Not started | Needs the supervisor |

The journey page currently pre-marks t3, t4 and t5 as done. They are complete only once the runs below are evaluated.

## 4. What is running right now

Thirteen training processes, queue managed by `scripts/run_phase2_month6b.sh` and `run_phase2_month6c.sh`. Logs: `results/logs/m6_*.log`.

| Group | Runs | Finished at 17:23 |
|---|---|---|
| Unconstrained MAPPO, 5 seeds, 500k steps | 5 | 5 |
| Joint Lagrangian agent, 5 seeds, 500k steps | 5 | 0 (≈ 75 % through) |
| Action-mask shield, with and without Lagrangian, 3 seeds | 6 | 1 |
| Five household populations, baseline and joint | 10 | 0 |
| Phase-1 baselines PPO / IPPO / MAPPO, 5 seeds | 15 | 0 (queued) |
| Real London households, 3 learners × 3 seeds | 9 | 0 (queued) |
| IEEE-118, 3 learners | 3 | 0 (queued last) |

Expected completion: about two hours from the snapshot.

## 5. What changed in this session (14 Nov)

* **Speed fix.** Windows Application Control now blocks the LightSim2Grid library, which silently slowed training 20-fold. A built-in NumPy Newton–Raphson solver replaces it and matches pandapower to 1e-7 pu.
* **Real data.** The Low Carbon London trial (5,402 households, half-hourly, with ACORN socio-economic groups) is downloaded and processed. Finding: real homes differ less by income than the synthetic population assumed.

  | Group | Real winter-weekday kWh/day | Synthetic assumption |
  |---|---|---|
  | Low (Adversity) | 9.6 | 4.9 |
  | Mid (Comfortable) | 11.7 | 7.4 |
  | High (Affluent) | 13.8 | 11.2 |

* **Action masking.** A comfort shield computed from each household's own state gives zero violations from the first training update.
* **IEEE-118.** The environment now runs on the 118-bus system with 60 agents.
* **Literature refresh.** The EU AI Act high-risk obligations moved from August 2026 to **2 December 2027** (Regulation (EU) 2026/1744). The proposal and review paper still state the old date.
* **Tooling.** pandoc installed (thesis builds to Word), one-command reproduction script, 61 tests passing.
* **Journey page.** Saved browser state can no longer hide completed work.

## 6. Next steps, in order

1. **Evaluate when the runs finish.**
   ```
   .venv/Scripts/python experiments/consolidate_month6.py
   ```
   This writes `results/tables/month6_*.csv` and the Month 6 figures.
2. **Write the Month 6 documents:** IEEE-118 feasibility decision (m6-t2), robustness and sensitivity report (m6-t3 to t5), Phase-2 milestone report (m6-t8), Month 6 log.
3. **Fold results into the thesis:** update Chapters 3–5 with the five-seed numbers, the real-data population and the mask-versus-Lagrangian comparison (m6-t13).
4. **Release and gate:** changelog 0.6.0, tag, back-up (m6-t14); Phase-2 gate review with the supervisor (m6-t15).
5. **Workshop paper** on zero-violation demand response without peak loss (m6-t11).
6. **Start Phase 3 in December:** federated averaging, differential privacy (ε ≤ 1.0), then SHAP explanations and the audit layer.

## 7. Decisions waiting for you or the supervisor

* **Fairness basis.** Accept relative burden as the thesis fairness metric, with equal-kWh reported as the counter-view.
* **A competing claim.** "Fairness-First AI in Demand Response" (IITCEE 2026) reports Jain 0.65 → 0.92. Its full text must be read before the thesis claims novelty on that number.
* **AI Act date.** Update the proposal, review paper and Chapters 1–2 to 2 December 2027.
* **Meeting records.** Outcomes of supervisor meetings #3 and #4 are blank in `docs/logs/month4_log.md` and `month5_log.md`. No notes exist; the notetaker was not admitted on 14 Oct, 28 Oct or 11 Nov.
* **Households per agent.** The proposal slide says about 50 households on IEEE-14. The implementation uses 14 cluster agents of 2,000 homes each, as in the scope note.
* **Machine settings.** Allowing LightSim2Grid in Smart App Control and leaving the "Silent" power profile would both shorten training. Neither was changed.

## 8. Where to look

| Need | File |
|---|---|
| Plan and status by month | `docs/roadmap.md`, `GovGridMARL - 12-Month Research Journey.html` |
| Change history | `CHANGELOG.md` |
| Phase-2 findings | `docs/reports/fairness_tradeoff.md`, `docs/reports/safety_results.md` |
| Thesis chapters | `docs/thesis/` (build: `make thesis`) |
| Machine and install notes | `docs/logs/compute_environment_2026-11.md` |
| New literature | `docs/lit_notes/lit_refresh_2026-11.md` |
| Re-run everything | `scripts/reproduce.sh` |
