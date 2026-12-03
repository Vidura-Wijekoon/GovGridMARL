# GovGridMARL — current stage

**Snapshot:** 3 Dec 2026 · repo v0.7.0, Month 8 tasks 1–5 on top · work planned to 9 Jan 2027 is done

**Thesis:** *Privacy-Preserving Multi-Agent Reinforcement Learning for Demand Response in Smart Grids* · W.M.K.G.V.B. Wijekoon (MSC/DSA/250) · Supervisor Dr. Akila Wijethunga · Co-supervisor Dr. Anuradha Ariyaratne · University of Sri Jayewardenepura

## 1. Where the project stands

**Phase 3 of 5.** Month 6 is closed except for the supervisor's gate sign-off. Month 7 (federated learning and privacy) is complete except for the supervisor meeting. Month 8 (explainability) has its first five tasks done, which is everything scheduled up to 9 January 2027. All of it was done on 3 December, about five weeks ahead of the plan.

| Phase | Window | Status |
|---|---|---|
| P1 Foundation & baseline | Jun–Aug | Done. |
| P2 Fairness & safety | Sep–Nov | Done. Targets met on the reference population, 5 of 5 seeds. **Gate sign-off pending.** |
| **P3 Privacy, explainability, audit** | Dec–Feb | Privacy done. Explainability one third done. Audit layer not started. |
| P4 Integration & compliance | Mar–Apr | Not started. |
| P5 Submission | May 2027 | Not started. |

Progress on the 180-task plan: 107 tasks done (Months 1–5, 13 of Month 6, 14 of Month 7, 5 of Month 8).

## 2. Privacy results (Month 7)

Reference population, 20 held-out days, three seeds, mean ± 95 % half-width.

| Configuration | ε per household-day | Peak cut % | Jain (relative) | Violating hours |
|---|---|---|---|---|
| Centralised IPPO + mask | none | 15.97 ± 0.32 | 0.968 | 0.000 |
| Federated averaging | none | 15.04 ± 0.54 | 0.964 | 0.000 |
| Federated + DP | 8 | 14.94 ± 1.67 | 0.953 | 0.000 |
| Federated + DP | 3 | 14.73 ± 1.02 | 0.954 | 0.000 |
| Federated + DP, from scratch | 1 | 13.36 ± 3.84 | 0.964 | 0.000 |
| Federated + DP | 0.5 | 13.90 ± 2.20 | 0.950 | 0.000 |
| **Public pre-training, then DP** | **1** | **15.07 ± 0.41** | 0.971 | 0.000 |
| Public pre-training only, no private data | 0 | 15.25 ± 0.16 | 0.955 | 0.000 |

* **Federation costs 0.93 points of peak reduction** (p = 0.006). Fairness and safety do not move.
* **ε = 1 from scratch misses the 15 % peak target** (13.4 %). Two no-cost remedies did not close the gap: step decay 12.4 %, larger batches 14.2 %.
* **ε = 1 with public pre-training meets every target in the mean** (15.07 %, 2 of 3 seeds at 15 % or more).
* **The public model alone does as well.** A model trained only on synthetic public households reaches 15.25 % on the private population without touching its data. Private fine-tuning adds nothing measurable.
* **Same on real London households:** public model 11.10 %, public then DP at ε = 1 11.07 %, federated training on the London data itself 10.69 %, DP from scratch 9.83 %.
* **Attacks.** Without noise the aggregator identifies the sender and its income group from every update, and a worst-case attacker identifies a household-day with certainty. At ε = 1: membership AUC 0.54 (theoretical bound 0.57), re-identification and group inference at chance.
* **Cumulative budget.** A household in all 195 rounds accumulates ε = 21 at ε = 1 per day.

Detail: `docs/thesis/06_privacy.md`, `docs/logs/month7_log.md`.

## 3. Explainability results (Month 8, tasks 1–5)

* Every curtailment decision can be explained with exact Shapley values over 15 named feature groups, in about one second.
* **Fidelity: the top 5 groups reproduce the action in 94.3 % of decisions** for the governed controller and 95.3 % for the private policy. The 90 % target is met.
* On decisions that differ from the default action the figure is 87.1 % and 70.2 %. Seven to eight groups are needed there.
* All sanity checks pass: efficiency, shield, agreement with the SHAP library (r = 0.98), randomisation, direction of price, solar and load.
* KernelSHAP is within 2 points of the exact fidelity at 0.02 s per decision. LIME agrees with the exact top-3 in only 53–62 % of cases.
* **Audit finding:** the governed controller uses the income group and household identity inputs directly, and hardly uses the burden signals. Fairness is reached through group-based behaviour.

Detail: `docs/reports/explainability_results.md`, `docs/design/explanation_targets.md`, `docs/logs/month8_log.md`.

## 4. Phase-2 results that still hold

| Configuration | Seeds | Peak cut % | Jain (relative) | Violating hours |
|---|---:|---:|---:|---:|
| Rule-based control | – | 15.0 | 0.997 | 0.290 |
| **Joint Lagrangian (safety + fairness)** | 5 | **15.24 ± 0.07** | 0.969 | **0.000** |
| MAPPO + comfort mask | 3 | 15.47 ± 0.44 | 0.975 | 0.000 |

Real London households: zero violations, 11.5 % peak cut. Learned constraints do not transfer to unseen households; the mask does. Detail: `docs/reports/phase2_milestone_report.md`.

## 5. Task status

| Month | Done | Open |
|---|---|---|
| 6 Nov | t1–t11, t13, t14 | t12 submission prep (no venue chosen), t15 gate sign-off |
| 7 Dec | t1–t14 | t15 supervisor meeting 5 |
| 8 Jan | t1–t5 | t6 templates (started), t7 real-time prototype, t8 latency, t9 validation across seeds, t10 fidelity tuning, t11 dashboards, t12 quality analysis, t13 figures (partly), t14 chapter, t15 meeting 6 |

## 6. What is running right now

Nothing. 152 training runs are logged, 42 of them from Month 7. 78 automated tests pass. Lint is clean.

## 7. Next steps, in order

1. **Supervisor meeting 5** with the Phase-2 gate sign-off and the privacy questions in section 8.
2. **Month 8, tasks 6–10:** wording of the explanation templates, a real-time explainer based on KernelSHAP, latency numbers, explanations repeated on all seeds, fidelity for non-default decisions.
3. **One privacy ablation worth doing:** a shared network without the household-id and income-group inputs, since these are what an unprotected update leaks.
4. **Month 9 in February:** audit log with 100 % decision coverage, runtime guardrail, Annex IV mapping.

## 8. Decisions waiting for you or the supervisor

* **How to state the privacy result.** Option A: "ε = 1 per household-day with all targets met, using public pre-training". Option B: "no private training data needed; federated DP is the fallback". The evidence supports both. B is the stronger and more unusual claim.
* **Privacy unit.** Is ε = 1 per household-day the reading of the proposal's target, given a cumulative ε of 21 over training?
* **Group-based control.** Is direct use of the income group by the controller acceptable? It is what produces the fairness result.
* **Fidelity reading.** All decisions (94 %, met) or non-default decisions (87 %, missed)?
* **Still open from November:** fairness basis, the IITCEE 2026 competing claim, the AI Act date in the proposal, blank outcomes of meetings 3 and 4, households per agent, machine settings.

## 9. Honest limits of this session

* Supervisor meetings 5 and 6 were not held. Their outcome sections are blank.
* Three seeds per privacy setting. Explanations on one seed per policy.
* The remedies at ε = 1 were compared on the protocol days, so that choice is not an independent test.
* The simulator has no occupancy variable. The occupancy attack in the plan was replaced by membership, re-identification and group inference.
* `test.html` was rebuilt but not viewed in a browser.
* Nothing was pushed. Commits and the tag are local.

## 10. Where to look

| Need | File |
|---|---|
| Plan and status by month | `docs/roadmap.md`, `GovGridMARL - 12-Month Research Journey.html` |
| Change history | `CHANGELOG.md` |
| Privacy chapter | `docs/thesis/06_privacy.md` |
| Explainability report | `docs/reports/explainability_results.md` |
| Monthly logs | `docs/logs/month7_log.md`, `docs/logs/month8_log.md` |
| Demo page | `test.html` |
| Re-run everything | `scripts/reproduce.sh` (stages `month7`, `month8`) |
