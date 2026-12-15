# GovGridMARL — current stage

**Snapshot:** 10 Dec 2026 · repo v0.7.0, Month 8 tasks 1–5 on top · plus the data and stack revision of December (sections 1a and 1b), pushed 15 Dec · work planned to 9 Jan 2027 is done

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

## 1a. Data and stack revision (9 Dec 2026, not reviewed by the supervisor)

Made after the examiner-style critique video. Full record: `docs/reports/data_and_stack_revision.md`. Video: `docs/video/GovGridMARL_revision.mp4`. Status page: `python scripts/revision_dashboard.py`.

**What changed.** The London data is now used as real days (5,566 households × 485 days × 48 half-hours), split by household and by day, with a locked test split. A second real dataset (Ausgrid, Australia) was added. The test network is the IEEE 33-bus distribution feeder, where homes are about 70 % of the load. A perfect-foresight optimum with a proven bound and a fixed-timetable baseline were added. The software stack did not change.

**New results** (feeder, 36 London validation days, homes never used in training, 3 seeds, 200,000 steps).

| Controller | Peak cut % | Share of optimum | Low-voltage half-hours per day |
|---|---|---|---|
| No control | 0.0 | | 6.6 |
| Rule + shield | 7.1 | 48 % | 1.6 |
| IPPO + shield | 9.1 | 62 % | 1.8 |
| MAPPO + shield | 9.1 | 62 % | 1.6 |
| MAPPO-Lagrangian + shield | 9.3 | 63 % | 1.5 |
| **Fixed timetable** | **12.4** | **84 %** | **0.9** |
| Best plan, peak only | 14.7 | 100 % | 2.6 |
| Best plan, voltage first | 14.1 | 96 % | 0.3 |

* **The 15 % target is at the physical ceiling.** The proven upper bound on these days is 14.9 %.
* **On London days the learners lose to a fixed timetable** on 35 or 36 of the 36 days. They beat the rule in the worst case (never a higher peak; the rule raises it on 5 of 36 days).
* **No clear benefit from the shared critic or the safety constraint** over independent learners with a shield.
* **Measured flexibility:** London households cut about 5 % under a price signal, almost equally in every income group. Australian hot-water circuits carry about 25 % of the energy. The assumed 15 / 25 / 35 % pattern is not supported. With behavioural flexibility the ceiling falls to 6.9 %.
* **Old results against the optimum:** on the 14-bus setting the learners reached 15.5 % where 21.8 % was possible, and 11.5 % on London homes where 15.8 % was possible.
* **Australian homes, no retraining** (22 validation days, 62 households): the London-trained learners reach 10.7 to 11.1 %, again 62 % of the optimum (17.7 %). The timetable reaches 8.5 % there and the learners beat it on 15 to 17 of 22 days. The sample is small, so this needs confirmation.

**The test split has not been opened.** It needs `--final` and is meant for one final table.

**Why the timetable won (10 Dec, `docs/reports/timetable_gap.md`).** The December reward pays for lowering the squared load in every half-hour; the metric counts only the day's peak. Scored on their own reward the learners beat the timetable (2.33 against 1.38) while cutting the peak less. They act in all 48 half-hours and only 37 % of their curtailment falls in the peak window.

| Controller | London, 36 days | Share of optimum | Low-voltage half-hours per day | Australia, 22 days |
|---|---|---|---|---|
| MAPPO + shield, December reward | 9.1 % | 62 % | 1.6 | 10.9 % |
| MAPPO + shield, peak term only | 8.0 % | 54 % | 2.1 | 10.2 % |
| **MAPPO + shield, daily-peak reward** | **11.9 %** | **81 %** | **0.5** | **13.1 %** |
| **Same, one network per agent** | **12.5 %** | **85 %** | **0.5** | 12.2 % |
| Fixed timetable | 12.4 % | 84 % | 0.9 | 8.5 % |

* **The gap was the goal, not the learning.** A reward equal to the fall of the daily peak (`peak_form: runmax`) closes 86 % of the gap to the timetable in London and beats it on 21 of 22 Australian days.
* **Three times the training changes nothing** (9.2 % against 9.1 %). **One network per agent changes nothing under the old reward** (9.1 %), but adds 0.6 points under the daily-peak reward: that learner is level with the timetable in London (p = 0.77) with fewer low-voltage half-hours. It transfers less well to Australia than the shared network.
* 18 training runs: six variants, three seeds, 200,000 steps (600,000 for longer training).
* **Consequence:** Months 4 to 8 used the squared-load reward. Their method comparisons should be repeated with the daily-peak reward.
* The daily-peak reward was chosen after looking at the validation days, so 11.9 % is not an untouched estimate. The test split is still locked.

## 1b. Evidence on the corrected setting (10 Dec, `docs/reports/december_evidence.md`)

64 training runs with the daily-peak reward; ten seeds for the four main learners; four sets of days with unseen homes, two of them never used for any choice. Not reviewed by the supervisor.

| Controller | London validation (36 days) | London weekends (14, fresh) | London, other winter (39, fresh) | Australia (66 days) |
|---|---|---|---|---|
| Best plan | 14.7 % | 15.8 % | 15.5 % | 16.9 % |
| **IPPO + shield** (10 seeds) | **12.8 %** (87 %) | **13.6 %** (86 %) | **13.4 %** (86 %) | **12.4 %** (73 %) |
| MAPPO, one network per agent (10) | 12.4 % | 13.2 % | 13.0 % | 11.7 % |
| MAPPO, shared network (10) | 11.9 % | 13.1 % | 12.3 % | 12.2 % |
| Constrained MAPPO, voltage (10) | 10.3 % | 10.7 % | 11.0 % | 11.5 % |
| Fixed timetable | 12.4 % | 13.6 % | 13.0 % | 7.4 % |

* **Ten seeds and fresh days confirm the headline.** Seed means of IPPO: 12.7 to 12.9 %. Share of the optimum is 86 to 87 % on all three London sets.
* **Independent learners are best on every set.** The shared critic costs about one point on London weekdays.
* **Level with the timetable in London, +5.0 points in Australia** (61 of 66 days).
* **Did not carry over:** the voltage constraint lowers the peak cut by 1.6 points and raises the low-voltage half-hours by 0.5 per day; federated learning costs 2.3 points and privacy at ε = 1 another 1.3 with unstable seeds (no public pre-training tried); explanation fidelity at five groups is 74 to 78 %, below the 90 % target.
* **Fairness holds without a fairness term** (Jain 0.94 to 0.96; the term changes nothing).
* Still open: one feeder, one family of learners (all PPO variants), assumed flexible share, 62 Australian households.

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

No training. The local status page (`scripts/revision_dashboard.py`) may still be serving on port 8765. 152 training runs are logged up to Month 8; the 9 feeder runs are in `results/runs_feeder` (no MLflow tracking). 89 automated tests pass (10 Dec). Lint is clean.

## 7. Next steps, in order

0. **Revision follow-up (sections 1a and 1b):** the timetable gap is explained (wrong reward), and the shared-critic, constraint, fairness and privacy comparisons were repeated with the daily-peak reward and ten seeds (section 1b). Still open before the progress presentation in the first week of January: a learner from another family, a second feeder, and a measured flexible share (`docs/reports/december_evidence.md`, sections 5 to 7).
1. **Supervisor meeting 5** with the Phase-2 gate sign-off, the privacy questions in section 8, and the revision in section 1a.
2. **Month 8, tasks 6–10:** wording of the explanation templates, a real-time explainer based on KernelSHAP, latency numbers, explanations repeated on all seeds, fidelity for non-default decisions.
3. **One privacy ablation worth doing:** a shared network without the household-id and income-group inputs, since these are what an unprotected update leaks.
4. **Month 9 in February:** audit log with 100 % decision coverage, runtime guardrail, Annex IV mapping.

## 8. Decisions waiting for you or the supervisor

* **How to state the privacy result.** Option A: "ε = 1 per household-day with all targets met, using public pre-training". Option B: "no private training data needed; federated DP is the fallback". The evidence supports both. B is the stronger and more unusual claim.
* **Privacy unit.** Is ε = 1 per household-day the reading of the proposal's target, given a cumulative ε of 21 over training?
* **Group-based control.** Is direct use of the income group by the controller acceptable? It is what produces the fairness result.
* **Fidelity reading.** All decisions (94 %, met) or non-default decisions (87 %, missed)?
* **Headline controller.** IPPO with the comfort shield and the daily-peak reward is best on all four day sets. Adopt it, and report the constraint, privacy and explanation results on the feeder as negative findings?
* **Reward.** Adopt the daily-peak reward as the standard, and re-run the Month 4 to 8 comparisons with it? Shared network (transfers) or one network per agent (best at home)?
* **Revision of 9 December.** Accept the feeder with real days as the reference setting? Report results as a share of the optimum instead of against 15 %? Which flexibility scenario is the headline? All of this is a proposal until the supervisor has seen it.
* **Still open from November:** fairness basis, the IITCEE 2026 competing claim, the AI Act date in the proposal, blank outcomes of meetings 3 and 4, households per agent, machine settings.

## 9. Honest limits of this session

* Supervisor meetings 5 and 6 were not held. Their outcome sections are blank.
* Three seeds per privacy setting. Explanations on one seed per policy.
* The remedies at ε = 1 were compared on the protocol days, so that choice is not an independent test.
* The simulator has no occupancy variable. The occupancy attack in the plan was replaced by membership, re-identification and group inference.
* `test.html` was rebuilt but not viewed in a browser.
* Everything up to the December revision was pushed to GitHub on 15 December. The tags `v0.6.0` and `v0.7.0` are local only.
* The first revision results of 9 December (section 1a) have three seeds and 200,000 steps; the evidence batch (section 1b) has ten seeds for the main learners. All numbers are from validation days.

## 10. Where to look

| Need | File |
|---|---|
| Plan and status by month | `docs/roadmap.md`, `GovGridMARL - 12-Month Research Journey.html` |
| Change history | `CHANGELOG.md` |
| Data and stack revision | `docs/reports/data_and_stack_revision.md`, `docs/evaluation_protocol.md` §8, `data/README.md` |
| Status page | `python scripts/revision_dashboard.py` |
| Grid replay (every controller on real days) | same server, `http://127.0.0.1:8765/grid`; or `results/grid_replay.html` |
| Privacy chapter | `docs/thesis/06_privacy.md` |
| Explainability report | `docs/reports/explainability_results.md` |
| Monthly logs | `docs/logs/month7_log.md`, `docs/logs/month8_log.md` |
| Demo page | `test.html` |
| Re-run everything | `scripts/reproduce.sh` (stages `month7`, `month8`) |
