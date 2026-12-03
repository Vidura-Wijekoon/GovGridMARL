# Explainability results: SHAP attributions, sanity checks, fidelity, LIME (m8-t1 to m8-t5)

Date: 3 December 2026. Reproduce with `python experiments/explain_policy.py`.
Definitions: `docs/design/explanation_targets.md`. Tables: `results/tables/month8_*.csv`.
Figures: `results/figures/month8_{importance,fidelity,local_example}.png`.

## Summary

1. The actor of each policy is explained with exact grouped Shapley values over 15 named feature groups.
   One explanation takes about one second on a laptop CPU.
2. All sanity checks pass for both policies.
3. **Fidelity at k = 5 is 94.3 % for the governed controller and 95.3 % for the federated private
   policy.** The proposal's target of 90 % is met. Three groups are already enough to reach 90 %.
4. The stricter reading does not meet the target at k = 5. On decisions that differ from the default
   action, fidelity at k = 5 is 87.1 % and 70.2 %. Seven and eight groups are needed to reach 90 %.
5. KernelSHAP with 300 model samples matches the exact ranking closely and is about 20 times faster. LIME is
   faster again but agrees less with the exact values and is less stable from run to run.
6. Audit finding: the governed controller uses the income group and the household identity directly
   (3.0 and 2.8 points on average), and hardly uses the running burden signals (0.7 and 0.2 points).

## 1. Setup

| Item | Value |
|---|---|
| Policies | Governed controller: joint Lagrangian + comfort mask, seed 0 (`results/runs_m6/mappo_lagrangian/seed0_jointmask_p42`). Federated private: FedAvg + DP at epsilon 1, seed 0 (`results/runs_m7/ippo_fed/seed0_fed_dp_e1`) |
| Decisions | 300 per policy, drawn at random from the 6,720 decisions of the 20 protocol days |
| Background | 32 decisions from five other days (seeds 20000 to 20004) |
| Method | All 32,768 coalitions of 15 feature groups, interventional value function, mask as context |
| Method comparison | First 60 of the 300 decisions, household identity held fixed for every method |

## 2. Sanity checks (m8-t3)

| Check | Governed | Federated + DP | Verdict |
|---|---|---|---|
| Efficiency, largest gap between the sum of attributions and output minus baseline | below 1e-4 | below 1e-4 | pass |
| Shield, largest attribution on a forbidden action | 0 | 0 | pass |
| Library, Pearson r between KernelSHAP with 4,000 samples and the exact values | 0.987 | 0.977 | pass |
| Randomisation, Spearman rho of signed attributions between the trained and a re-initialised network | 0.29 | 0.23 | pass, threshold 0.5 |
| Direction, price now: rank correlation of value and attribution | +0.91 | +0.78 | as expected |
| Direction, solar availability | -0.76 | -0.75 | as expected |
| Direction, own flexible load | +0.92 | +0.69 | as expected |

The unit tests add the dummy axiom, the agreement with `shap.explainers.Exact` on a small network, and
the brute-force definition of the Shapley value (`tests/test_explainability.py`, 6 tests).

The randomisation value is not zero. A re-initialised network still responds to the inputs that vary
most, so some rank agreement is expected. The trained attributions are clearly different from it.

## 3. What drives curtailment

Mean absolute attribution on the expected curtailment, in points of the curtailment range.

| Feature group | Governed controller | Federated + DP |
|---|---|---|
| price now | 7.5 | 2.3 |
| own inflexible load | 5.5 | 1.3 |
| own flexible load | 5.4 | 0.9 |
| solar availability | 5.4 | 1.9 |
| aggregate residential load | 3.9 | 0.9 |
| income group | 3.0 | 1.4 |
| household identity | 2.8 | 1.1 |
| time of day | 2.5 | 6.2 |
| bus voltage | 2.0 | 2.3 |
| price next hour | 2.0 | 0.4 |
| own load forecast, next hour | 1.3 | 2.6 |
| previous action | 0.7 | 1.2 |
| own curtailment burden | 0.7 | 0.1 |
| max line loading | 0.6 | 0.5 |
| burden vs population mean | 0.2 | 0.03 |

Reading:

- The governed controller is price and load driven. It curtails when the tariff is high, its own load is
  high and solar output is low. That is the intended behaviour.
- The private policy is mostly a clock. Time of day carries 6.2 points and everything else is small. It
  takes the default action in 84 % of decisions, against 61 % for the governed controller. Noise in
  training leaves a simpler schedule-like policy. This matches its lower peak reduction (Section 6.5 of
  the privacy chapter; this is the model trained from scratch, not the pre-trained one).
- Both policies use the income group and the household identity. For the governed controller these two
  static inputs carry 5.8 points together, while the two burden signals carry 0.9. The fairness result
  of Chapter 4 is therefore reached mainly through fixed per-group behaviour, not through reacting to
  accumulated burden. This is a design finding for the audit trail: an operator who reads "income group
  = low, minus 4 points" sees a group-based rule, and the documentation must say that it is intended.

## 4. Fidelity (m8-t4)

Share of decisions in which the policy, shown only the k top-ranked groups, takes the same action.

| k groups kept | Governed, SHAP | Governed, random | Fed + DP, SHAP | Fed + DP, random |
|---|---|---|---|---|
| 0 | 61.3 % | 61.3 % | 84.3 % | 84.3 % |
| 1 | 65.0 % | 60.6 % | 84.3 % | 84.3 % |
| 2 | 82.0 % | 61.4 % | 85.0 % | 84.3 % |
| 3 | 90.7 % | 61.8 % | 90.7 % | 84.3 % |
| 4 | 94.0 % | 63.9 % | 92.7 % | 84.4 % |
| **5** | **94.3 %** | 64.8 % | **95.3 %** | 84.8 % |
| 8 | 96.7 % | 70.6 % | 98.7 % | 87.3 % |

On the decisions that differ from the default action (39 % and 16 % of decisions):

| k | Governed, SHAP | Governed, random | Fed + DP, SHAP | Fed + DP, random |
|---|---|---|---|---|
| 3 | 79.3 % | 5.5 % | 40.4 % | 0.0 % |
| 5 | 87.1 % | 15.7 % | 70.2 % | 3.4 % |
| 7 | 90.5 % | 25.5 % | 89.4 % | 13.6 % |
| 8 | 92.2 % | 31.9 % | 93.6 % | 19.1 % |

Error of the expected curtailment at k = 5: 4.0 points and 2.8 points. With a random ranking: 16.1 and
10.4 points. Removing the three top-ranked groups moves the expected curtailment by 20.4 and 11.4 points.
Removing three random groups moves it by 6.3 and 3.8 points.

**Verdict.** The 90 % target is met under the definition fixed before the study. The headline number is
helped by decisions where the policy does what it does on a typical hour. For the non-default decisions,
which are the ones a household would ask about, a five-feature explanation is right 87 % of the time for
the governed controller. Explanations shown to users should therefore list up to seven drivers for
non-default decisions, or state the coverage.

## 5. Method comparison (m8-t5)

60 decisions per policy, household identity fixed, 14 groups.

Governed controller:

| Method | Fidelity at 3 | Fidelity at 5 | Rank agreement with exact | Top-3 overlap with exact | Top-3 stability over two runs | Time per decision |
|---|---|---|---|---|---|---|
| Exact Shapley | 86.7 % | 88.3 % | 1.00 | 1.00 | 1.00 | 0.50 s |
| KernelSHAP, 300 samples | 88.3 % | 86.7 % | 0.91 | 0.86 | 0.90 | 0.021 s |
| LIME, 1,000 samples | 83.3 % | 78.3 % | 0.85 | 0.62 | 0.88 | 0.010 s |
| Random ranking | 56.7 % | 58.3 % | n/a | 0.14 | n/a | 0 |

Federated + DP:

| Method | Fidelity at 3 | Fidelity at 5 | Rank agreement with exact | Top-3 overlap with exact | Top-3 stability | Time per decision |
|---|---|---|---|---|---|---|
| Exact Shapley | 91.7 % | 96.7 % | 1.00 | 1.00 | 1.00 | 0.30 s |
| KernelSHAP, 300 samples | 91.7 % | 96.7 % | 0.92 | 0.91 | 0.88 | 0.017 s |
| LIME, 1,000 samples | 90.0 % | 96.7 % | 0.73 | 0.53 | 0.72 | 0.010 s |
| Random ranking | 85.0 % | 85.0 % | n/a | 0.16 | n/a | 0 |

Reading:

- Exact Shapley is the reference and is deterministic. It is affordable here because the actor is small
  and there are only 15 groups.
- KernelSHAP stays within 2 points of the exact fidelity at about a twentieth of the cost. It is the
  candidate for explaining every decision online. Its top-3 set changes between two runs in about one
  decision in nine.
- LIME gives a different top-3 from the exact values in roughly four decisions out of ten. On the
  governed controller its fidelity at 5 is 10 points lower. LIME is not recommended as the primary
  explainer.
- With 60 decisions the fidelity numbers in this section carry an uncertainty of about 8 points. The
  300-decision numbers in Section 4 are the ones to quote.

## 6. Example explanations

Generated by `describe()`; the full set is in `results/tables/month8_examples.json`.

- "Curtailment level 3 of 4 (45 % of flexible load); expected level 71 % of the range against 36 % on a
  typical hour. Main drivers: aggregate residential load (+14 pts), household identity (+9 pts), solar
  availability (+8 pts)."
- "Curtailment level 1 of 4 (15 % of flexible load); expected level 25 % of the range against 36 % on a
  typical hour. Main drivers: price now (-10 pts), own inflexible load (-5 pts), aggregate residential
  load (-3 pts)."

## 7. Limitations

- One seed per policy. The importance ranking should be repeated on the other seeds before it enters the
  thesis as a result.
- Interventional sampling creates off-distribution inputs. A conditional value function would attribute
  differently among correlated inputs such as time of day, price and solar.
- The mask is context. The explanation says that the shield acted, not why the comfort budget was spent.
- Explanations cover the actor only. The Lagrange multipliers and the critic are not explained.

## 8. Open for the rest of Month 8

Natural-language templates (t6, a first `describe()` exists), the real-time prototype and its latency
(t7, t8, KernelSHAP at 0.02 s is the starting point), validation against policy behaviour across seeds
(t9), fidelity tuning for non-default decisions (t10), dashboards, figures and the chapter draft (t11 to
t14), supervisor meeting 6 (t15).
