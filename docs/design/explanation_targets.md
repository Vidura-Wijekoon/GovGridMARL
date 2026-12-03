# Explanation targets and fidelity definition (m8-t2, m8-t4)

Status: fixed on 3 December 2026 for Month 8. Code: `src/govgridmarl/explainability/shap_explainer.py`,
study: `experiments/explain_policy.py`, tests: `tests/test_explainability.py`.

## 1. Who needs an explanation, and of what

| Reader | Question | Explanation target |
|---|---|---|
| Household | Why was my flexible load reduced this hour, and by this much? | Chosen curtailment level of one household in one hour |
| DSO operator | What is driving curtailment across the feeder right now? | Expected curtailment, aggregated over households |
| Regulator, auditor | Does the controller treat income groups differently, and on what basis? | Attribution of the income group and identity inputs, per group |

The unit of explanation is therefore one **decision**: one household cluster, one hour. A decision is the
actor's distribution over the five curtailment levels given that household's observation.

## 2. What is attributed

The explainer attributes the action probabilities `p_0 .. p_4`. Three scalar targets are read from them.
All three are linear in the probabilities, so one Shapley computation serves all of them.

| Target | Definition | Used for |
|---|---|---|
| `curtailment` | `sum_k p_k * k / 4`, between 0 and 1 | Headline explanation, global importance |
| `action` | `p_a` of the level that was taken | Ranking for the fidelity test |
| `any` | `1 - p_0` | "Why curtail at all" |

Attributions are reported in **points of the curtailment range**. An attribution of +20 points means the
feature moved the expected level by one fifth of the range from the level on a typical hour.

Logits are not explained. They are unbounded, and under the comfort shield the masked logits are not
meaningful.

## 3. Features

The 17 observation entries and the household id are grouped into 15 named quantities.

| Group | Inputs | Visible to |
|---|---|---|
| time of day | sin, cos of the hour | public |
| own inflexible load, own flexible load, own load forecast | 3 entries | household only |
| price now, price next hour | 2 entries | public (tariff) |
| solar availability | 1 entry | public |
| bus voltage, max line loading, aggregate residential load | 3 entries | DSO broadcast |
| own curtailment burden, burden vs population mean | 2 entries | household and aggregator |
| previous action | 1 entry | household only |
| income group | one-hot, 3 entries | household only |
| household identity | id one-hot of the shared network | fixed per household |

Grouping is part of the definition. A person cannot act on "sin of the hour", and a one-hot split across
three attributions would understate the role of the income group.

## 4. Value function

Interventional Shapley values with a background sample. A coalition keeps its groups at their actual values
and fills the others from each of 32 background decisions drawn from five days outside the evaluation set.
All `2^15` coalitions are evaluated, so the values are exact for that background. There is no sampling error
to tune.

Known limitation: replacing features independently produces some input combinations that never occur, for
example a peak price at the solar maximum. This is the standard trade-off of interventional Shapley values.
It attributes to what the model uses, not to what correlates with it, which is the property an audit needs.

The comfort shield is **context**, not a feature. The mask is applied in every coalition, and the explanation
states when the shield restricted the choice. Forbidden levels receive exactly zero attribution, which is
tested.

## 5. Fidelity

The proposal sets "SHAP fidelity of 90 % or more". The thesis uses a definition measured on the policy
itself, because a surrogate-based score would be 100 % by construction for exact Shapley values.

**Fidelity at k** is the share of decisions in which the policy, shown only the k top-ranked feature groups
with the rest resampled from the background, takes the same action as the full policy.

- Headline number: fidelity at k = 5, a third of the groups. Target 90 % or more.
- Also reported: the smallest k that reaches 90 %, the same on decisions that differ from the default action,
  the error of the expected curtailment at k, and the deletion curve.
- Every number is reported next to a random ranking of the same size.

## 6. Sanity checks before any explanation is trusted (m8-t3)

1. Efficiency: attributions sum to output minus baseline.
2. Dummy: a feature equal to its background value gets zero.
3. Shield: forbidden actions get zero.
4. Library: agreement with the `shap` package on the same game.
5. Randomisation: attributions of a re-initialised network do not resemble those of the trained one.
6. Direction: the sign of the price, solar and load attributions matches the tariff logic.

## 7. Out of scope for Month 8

Explanations of the critic, of the Lagrange multipliers and of joint multi-household decisions. Natural
language templates and the audit log link are Month 8 tasks t6 onward.
