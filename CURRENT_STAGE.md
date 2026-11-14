# GovGridMARL — current stage

**Snapshot:** 14 Nov 2026, end of day · repo v0.6.0 · last commit `7d14fa3`

**Thesis:** *Privacy-Preserving Multi-Agent Reinforcement Learning for Demand Response in Smart Grids* · W.M.K.G.V.B. Wijekoon (MSC/DSA/250) · Supervisor Dr. Akila Wijethunga · Co-supervisor Dr. Anuradha Ariyaratne · University of Sri Jayewardenepura

## 1. Where the project stands

**Phase 2 of 5, Month 6 of 12 (Nov 2026: consolidation and scale test).** Months 1–5 are complete. In Month 6, tasks 1–8 and 10 are done: all 53 experiments have run and been evaluated, and the Phase-2 milestone report is written. What remains is the workshop paper, the chapter updates, the release tag and the gate review with the supervisor.

| Phase | Window | Status |
|---|---|---|
| P1 Foundation & baseline | Jun–Aug | Done. Gate passed; five-seed confirmation closed 14 Nov. |
| **P2 Fairness & safety** | Sep–Nov | Targets met on the reference population, 5 of 5 seeds. **Gate review pending.** |
| P3 Privacy, explainability, audit | Dec–Feb | Not started (stubs only). |
| P4 Integration & compliance | Mar–Apr | Not started. |
| P5 Submission | May 2027 | Not started. |

Progress on the 180-task plan: 84 tasks done (Months 1–5 plus nine of Month 6).

## 2. Results that hold today

Reference population, 20 held-out days, mean over seeds:

| Configuration | Seeds | Peak cut % | Jain (relative) | Violating hours | All three targets |
|---|---:|---:|---:|---:|---|
| Rule-based control | – | 15.0 | 0.997 | 0.290 | no |
| MAPPO, efficiency only (Phase 1) | 5 | 15.60 ± 0.09 | 0.977 | 0.292 | no |
| MAPPO + fairness shaping | 5 | 15.60 ± 0.05 | 0.987 | 0.296 | no |
| **Joint Lagrangian (safety + fairness)** | 5 | **15.24 ± 0.07** | 0.969 | **0.000** | **yes, 5 of 5 seeds** |
| MAPPO + comfort mask | 3 | 15.47 ± 0.44 | 0.975 | 0.000 | yes, 3 of 3 |

* **Zero violations cost 0.36 points of peak reduction.**
* **Five synthetic populations:** the joint agent passes on four; one reaches 13.2 %, as does the unconstrained baseline there.
* **Real London households:** zero violations, but an 11.5 % peak cut. Real evening demand is a flat plateau.
* **Stress tests:** heat wave, line outages and lost signals leave comfort violations at or near zero.
* **The learned constraint does not transfer.** On unseen households or a 10 % tighter comfort limit it violates in 20–25 % of hours; the action mask stays at zero. The two are used together from here on.
* **IEEE-118, 60 agents:** the mask learner reaches 15.3 % with zero comfort violations; thermal ratings on that case are not yet calibrated. Kept as a scale demonstration only.
* **Fairness:** equal-kWh burden is infeasible on this population (at most a 9 % peak cut at Jain 0.85), so fairness is measured on relative burden.

Full detail: `docs/reports/phase2_milestone_report.md`. Presentation version: `test.html`.

## 3. Month 6 task status

| Task | Status | Notes |
|---|---|---|
| m6-t1 IEEE-118 scale-up | Done | 60 agents on case118, three runs evaluated |
| m6-t2 IEEE-118 feasibility | Done | Scale demonstration, not a gate dependency |
| m6-t3 Larger / contingency cases | Done | Heat wave, N-1, signal loss, unseen households |
| m6-t4 Robustness across profiles & seeds | Done | Five seeds, five populations, real London data |
| m6-t5 Threshold sensitivity | Done | Comfort tolerance and thermal rating sweeps |
| m6-t6 Consolidate Phase-2 results | Done | Tables and figures `results/*/month6_*` |
| m6-t7 Reproducibility scripts | Done | `scripts/reproduce.sh` |
| m6-t8 Phase-2 milestone report | Done | `docs/reports/phase2_milestone_report.md` |
| m6-t9 Code review & refactor | Partly done | Trainer review open |
| m6-t10 Literature refresh | Done | `docs/lit_notes/lit_refresh_2026-11.md` |
| m6-t11 Workshop paper draft | Not started | |
| m6-t12 Submission prep (optional) | Not started | |
| m6-t13 Update Methods + Results chapters | Not started | |
| m6-t14 Back up & tag release | Not started | Changelog 0.6.0 is written |
| m6-t15 Phase-2 gate review | Not started | Needs the supervisor |

## 4. What is running right now

Nothing. All 53 Month 6 runs finished on 14 Nov (118 runs logged in total).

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

1. **Hold the Phase-2 gate review** with the supervisor, using `test.html` and the milestone report (m6-t15).
2. **Update thesis Chapters 3–5** with the five-seed numbers, the real London population and the mask-versus-Lagrangian comparison (m6-t13).
3. **Tag and back up the release** after the review (m6-t14).
4. **Draft the workshop paper** on zero-violation demand response without peak loss (m6-t11).
5. **Start Phase 3 in December:** federated averaging, differential privacy (ε ≤ 1.0), then SHAP explanations and the audit layer.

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
