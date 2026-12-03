# Month-8 Log — Explainability (plan to 9 Jan 2027, written 3 Dec 2026)

**Period:** January 2027, tasks scheduled to 9 January · **Phase:** P3 Privacy, XAI & Audit · **Author:** Vidura

The first five tasks of Month 8 were done ahead of schedule on 3 December 2026, directly after Month 7.
Nothing in this log happened in January.

## Deliverables

| # | Task | Status | Evidence |
|---|------|--------|----------|
| m8-t1 | Integrate SHAP attribution | Done | `src/govgridmarl/explainability/shap_explainer.py` (`ShapExplainer`, exact grouped Shapley values of the actor); `shap` 0.49.1 as cross-check and as KernelSHAP |
| m8-t2 | Define explanation targets | Done | `docs/design/explanation_targets.md`: decision unit, three targets, 15 feature groups, mask as context, fidelity definition |
| m8-t3 | Compute & sanity-check SHAP | Done | `experiments/explain_policy.py`, 300 decisions × 2 policies; `results/tables/month8_sanity.csv`; `tests/test_explainability.py` (6 tests) |
| m8-t4 | Measure SHAP fidelity | Done, target met at k = 5 | 94.3 % (governed controller), 95.3 % (federated + DP); 87.1 % and 70.2 % on non-default decisions |
| m8-t5 | Add LIME comparison | Done | `results/tables/month8_methods.csv`: exact Shapley, KernelSHAP, LIME, random |
| m8-t6 | Build NL explanation templates | Started | `describe()` produces one-sentence explanations; wording not reviewed |
| m8-t7 | Prototype real-time explanations | Open | KernelSHAP with 300 samples takes 0.02 s per decision |
| m8-t8 | Evaluate explanation latency | Open | first timings in `month8_methods.csv` |
| m8-t9 | Validate against policy behaviour | Open | repeat on all seeds; conditional value function |
| m8-t10 | Tune to fidelity ≥ 90 % | Open | headline target met; non-default decisions need 7 to 8 groups |
| m8-t11 | Build example dashboards | Open | |
| m8-t12 | Analyse explanation quality | Open | |
| m8-t13 | Generate XAI figures | Partly | `month8_importance.png`, `month8_fidelity.png`, `month8_local_example.png` |
| m8-t14 | Draft Explainability section | Open | `docs/reports/explainability_results.md` is the source |
| m8-t15 | Supervisor meeting #6 | Open | |

## Decisions

1. **Exact Shapley values, not sampling, as the reference.** The actor is small and 15 feature groups give
   32,768 coalitions. One explanation costs about one second.
2. **Fidelity is measured on the policy.** Keep the k top-ranked groups, resample the rest, check the
   action. A surrogate-based score would be 100 % by construction.
3. **The comfort shield is context.** The mask is applied in every model evaluation and named in the
   explanation.
4. **KernelSHAP is the online candidate, LIME is not.** KernelSHAP stays within 2 points of the exact fidelity at about
   a twentieth of the cost. LIME disagrees with the exact top-3 in about four decisions out of ten.

## Findings

* The governed controller is driven by price, own load and solar availability, with the expected signs.
* The private policy at epsilon 1 is mostly a clock. Time of day carries 6.2 of its attribution points and
  it takes the default action in 84 % of decisions.
* Both policies use the income group and the household identity directly. The burden signals carry almost
  no attribution. Fairness is reached through fixed per-group behaviour. This needs a sentence in the
  governance chapter and a question to the supervisor.
* Fidelity at k = 5 meets 90 % overall and misses it on non-default decisions (87.1 %, 70.2 %).

## Known issues / open items

* One seed per policy.
* Interventional value function: off-distribution inputs when price, solar and time are resampled
  independently.
* The randomisation check gives a rank correlation of 0.23 to 0.29, not zero.

## Supervisor meeting #6 (m8-t15)

Not held. Proposed agenda:

1. Is fidelity at k = 5 on all decisions the right reading of the 90 % target, or should it be the
   non-default decisions?
2. Is direct use of the income group by the controller acceptable, given that it produces the fairness
   result?
3. Which reader comes first for the templates: household, operator or auditor?

**Outcome:** _to be filled in after the meeting._
