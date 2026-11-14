# Phase-2 Milestone Report — Fairness & Safety (tasks m6-t1 … m6-t6, m6-t8)

**Phase window:** Sep–Nov 2026 · **Gate:** Jain ≥ 0.85; ≥ 15 % peak cut; zero safety violations · **Evaluated:** 14 Nov 2026 (`experiments/consolidate_month6.py`) · **Verdict on the reference population:** **met on 5 of 5 seeds**; qualifications in §5.

Runs: 53 in Month 6 (`scripts/run_phase2_month6{,b,c}.sh`), 118 logged since Phase 1. Tables: `results/tables/month6_{per_run,summary,targets}.csv`, `phase1_five_seed.csv`. Figures: `results/figures/month6_{benchmark,robustness,sensitivity,training_curves}.png`. Interactive summary: `test.html`.

## 1. Gate result (population 42, 20 protocol days, deterministic policy)

| configuration | seeds × steps | peak cut % | Jain relative | Jain kWh | violating hours | all three targets |
|---|---|---:|---:|---:|---:|---|
| no control | – | 0.0 | 1.000 | 1.000 | 0.000 | no |
| rule-based DR | – | 15.0 | 0.997 | 0.718 | 0.290 | no |
| rule-based DR + comfort mask | – | 13.5 | 0.992 | 0.704 | 0.000 | no |
| PPO centralised, efficiency only | 5 × 250k | 15.83 ± 0.16 | 0.974 | 0.653 | 0.279 | no |
| IPPO, efficiency only | 5 × 250k | 15.80 ± 0.11 | 0.968 | 0.641 | 0.288 | no |
| MAPPO, efficiency only (Phase-1 baseline, m3-t9 closed) | 5 × 250k | 15.60 ± 0.09 | 0.977 | 0.656 | 0.292 | no |
| MAPPO + fairness shaping (λ = 2) | 5 × 500k | 15.60 ± 0.05 | 0.987 | 0.683 | 0.296 | no |
| **joint Lagrangian (safety + fairness constraints)** | 5 × 500k | **15.24 ± 0.07** | 0.969 | 0.643 | **0.000** | **yes, 5/5** |
| MAPPO + comfort mask | 3 × 250k | 15.47 ± 0.44 | 0.975 | 0.652 | 0.000 | yes, 3/3 |
| joint Lagrangian + mask | 3 × 250k | 15.41 ± 0.27 | 0.971 | 0.647 | 0.000 | yes, 3/3 |

Governance costs 0.36 percentage points of peak reduction and 0.4 % of the daily bill. The October result (targets met on two of three populations with three seeds at 120k steps) is confirmed and tightened: the confidence interval on peak reduction is ± 0.07.

## 2. Robustness across household populations and real data (m6-t4)

| population | unconstrained: peak % / violations | joint: peak % / violations | joint meets gate |
|---|---:|---:|---|
| synthetic 0 | 13.2 / 0.248 | 13.2 / 0.000 | no (peak) |
| synthetic 1 | 15.5 / 0.246 | 15.3 / 0.000 | yes |
| synthetic 2 | 15.6 / 0.208 | 15.5 / 0.000 | yes |
| synthetic 3 | 16.0 / 0.250 | 15.9 / 0.000 | yes |
| synthetic 4 | 15.0 / 0.248 | 15.2 / 0.000 | yes |
| **real London households (LCL), 3 seeds** | 11.9 / 0.308 | 11.5 / 0.000 | no (peak) |

Safety and fairness hold on every population. The peak target fails where the population has less flexibility at the peak hour; in those cases the unconstrained learner fails it too, so it is a property of the households, not a cost of the constraints.

**Real data.** `scripts/build_lcl_dataset.py` processed 167.9 million half-hourly readings of the Low Carbon London trial into winter-weekday profiles for 5,402 households with ACORN groups. Measured winter-weekday energy: Adversity 9.6, Comfortable 11.7, Affluent 13.8 kWh/day (ratio 1.44; the synthetic generator assumes 2.3). Cluster load factor 0.62 against 0.42 synthetic, evening peak at 19:00. Real evening demand is a plateau, so shaving one hour moves the peak to the next; the reachable peak cut with the present flexibility model is about 11–12 %. Mask learner on LCL: 11.2 %, zero violations.

## 3. Stress, contingency and sensitivity (m6-t3, m6-t5)

Comfort-violating hours (share) / peak cut (%), population 42:

| scenario | unconstrained | joint Lagrangian | MAPPO + mask |
|---|---:|---:|---:|
| nominal | 0.296 / 15.6 | 0.000 / 15.2 | 0.000 / 15.5 |
| heat wave (demand × 1.3, background × 1.25) | 0.325 / 15.5 | 0.000 / 15.3 | 0.000 / 15.2 |
| broadcast lost in 30 % of hours | 0.292 / 16.0 | 0.007 / 15.5 | 0.000 / 15.8 |
| broadcast lost in 60 % of hours | 0.273 / 15.2 | 0.006 / 14.7 | 0.000 / 15.1 |
| N-1, line B1–B5 out | 0.292 / 15.6 | 0.000 / 14.5 | 0.000 / 15.4 |
| N-1, line B10–B11 out | 0.292 / 15.5 | 0.000 / 14.7 | 0.000 / 15.4 |
| N-1, line B13–B14 out | 0.292 / 15.7 | 0.000 / 15.0 | 0.000 / 15.6 |
| unseen households (population 0) | 0.257 / 12.9 | **0.203** / 12.8 | 0.000 / 11.5 |
| comfort tolerance × 0.9 | 0.333 / 15.6 | **0.216** / 15.3 | 0.000 / 15.1 |
| comfort tolerance × 0.8 | 0.333 / 15.6 | **0.250** / 15.3 | 0.000 / 13.1 |
| comfort tolerance × 1.1 | 0.292 / 15.6 | 0.000 / 15.3 | 0.000 / 15.6 |
| thermal rating × 1.3 | 0.294 / 15.7 | 0.000 / 15.2 | 0.000 / 15.6 |

1. **Heat wave, outages, lost signals:** the governed controllers keep comfort violations at or near zero with at most 0.7 points of peak loss. Thermal overloads under the heat wave (58 % of hours) and the outages (67–100 %) are identical for every policy and for no control; they cannot be relieved by residential flexibility (≈ 8 % of system peak) and are reported as planning cases.
2. **The learned constraint is specific to what it was trained on.** Moved to unseen households or to a comfort limit 10 % tighter, the Lagrangian policy violates in 20–25 % of hours: it has learned its population's limits, not the rule. The mask reads the limit at run time and stays at zero in both cases, paying in peak reduction only when the limit itself is tighter.
3. **Thermal rating** is not sensitive in the range 1.3–1.6 × nominal flow on nominal days (first overloads appear at 1.3: 2–4 % of hours).

Consequence for the design: the learned constraint and the deterministic mask are complements. The thesis keeps the Lagrangian for constraints that need network information (thermal, voltage, fairness) and adds the mask as the runtime guardrail for the per-household limit; this is the first component of the Month-9 governance layer.

## 4. IEEE-118 scale test (m6-t1) and feasibility decision (m6-t2)

Environment: pandapower `case118`, 60 household-cluster agents (6,000 homes each, 294 MW residential peak, 7 % of the 4,242 MW system), clusters on the weakest load buses first, ratings at 1.1 × the envelope of the daily operating range, built-in NumPy Newton–Raphson at 2.7 ms per solve, 13 ms per environment step. One seed, 100k steps (≈ 70 min each at 345 steps/s).

| learner | peak cut % | comfort violations | thermal violations | Jain relative | all three targets |
|---|---:|---:|---:|---:|---|
| MAPPO + fairness shaping | 15.1 | 0.292 | 0.000 | 0.963 | no |
| MAPPO + comfort mask | **15.3** | **0.000** | 0.000 | 0.953 | **yes** |
| joint Lagrangian | 13.0 | 0.000 | 0.000 | 0.918 | no (peak) |

* Sixty agents learn on the 118-bus system with the same code and hyper-parameters; shared-parameter MAPPO scales without modification, and the mask learner meets all three Phase-2 targets there (one seed).
* The joint Lagrangian is slower to recover peak reduction at this budget (13.0 % after 100k steps).
* Nominal days have no thermal or voltage violation (max loading 0.96). Under the heat wave 58 % of hours exceed a rating for every policy, as on IEEE-14.
* **Solver validation.** On `case118` LightSim2Grid's pandapower import does not reproduce pandapower (voltages differ by 0.014 pu, branch loadings by up to 0.28), while the built-in NumPy solver matches it to 10⁻¹¹. The environment therefore always uses the NumPy solver for IEEE-118. A first evaluation on 14 Nov that had silently picked LightSim2Grid showed 30 % thermal violations; that number was a solver artefact and is withdrawn.

**Decision (m6-t2):** IEEE-118 stays in the thesis as a *scale demonstration* (one table: learnability, step time, mask result) and is not a dependency of any gate, as stated in the proposal ("stretch goal, not a dependency"). Phase 3 and 4 experiments run on IEEE-14. Estimated cost of a full five-seed 118-bus study: ≈ 30 laptop-hours per configuration, deferred to future work.

## 5. Qualifications of the gate verdict

| item | status |
|---|---|
| Fairness basis | Jain on relative burden (amended 20 Oct with a feasibility study). On kWh burden the index is 0.64; no controller can reach 0.85 at a 15 % peak cut on this population. |
| Peak target | Met on the reference population and on 4 of 5 synthetic populations; 11.5 % on real London households. Read against no control; rule-based control also reaches 15.0 % but with 29 % violating hours. |
| Renewable-use target (+10 %) | Not evaluated: the generation-mix scenario exists, the controller is not yet mix-aware. |
| Frequency target | Out of scope (quasi-static power flow). |
| Convergence flag | The 5 %-slope rule is not met by the constrained runs at 500k steps because the multipliers keep drifting slowly; returns and KPIs are stable (CI ± 0.07). The rule needs a constrained-RL variant. |

## 6. Gate review checklist (m6-t15, to be held with the supervisor)

- [x] Zero safety violations on the protocol days, five seeds
- [x] Jain ≥ 0.85 (relative burden), five seeds
- [x] Peak cut ≥ 15 % on the reference population, five seeds
- [x] Stress, N-1, communication-failure and transfer tests run and reported
- [x] Threshold sensitivity reported
- [x] Real-data population evaluated
- [x] One-command reproduction (`scripts/reproduce.sh`)
- [ ] Supervisor decision on the fairness basis and on the primary population (synthetic or London)
- [ ] Chapters 3–5 updated with the Month-6 results (m6-t13)
- [ ] Release tagged and backed up (m6-t14)

**Recommendation:** proceed to Phase 3 on IEEE-14 with the joint Lagrangian + mask configuration as the governed controller, and carry the real-data peak shortfall as an explicit thesis finding.
