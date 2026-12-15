# Evidence on the corrected setting (10 December 2026)

Status: proposal for the supervisor. Not committed. Validation homes only; the locked test split
was not touched.

The progress review of 10 December called the new evidence thin: three seeds, validation days
that had been used to choose the reward, an Australian result on every third day, and no
fairness, safety, privacy or explanation result on the new setting. This report closes those
gaps with 64 training runs and four sets of evaluation days.

Setting for everything below: IEEE 33-bus feeder, real London days at half-hourly steps,
daily-peak reward (`peak_form: runmax`), comfort shield, 200,000 training steps (privacy runs:
600,000). `scripts/run_december_plan.sh`, `scripts/evaluate_december_plan.sh`.

## 1. Answer

* **The headline holds with ten seeds and on days never used for any choice.** The best
  learner reaches 86 to 87 % of the proven optimum on three London day sets and 73 % on
  Australian homes without retraining.
* **Independent learners are the best controller.** IPPO beats the shared-critic learner on
  every day set. A shared critic is not just unnecessary here: it costs about one point.
* **The learner is level with the fixed timetable in London and far ahead in Australia.** It is
  never significantly worse, and it has fewer low-voltage half-hours on two of three London sets.
* **Three earlier claims do not carry over to the new setting.** The voltage constraint makes
  things worse. Federated learning costs 2.3 points, and privacy at ε = 1 another 1.3 with
  unstable seeds. The explanations reach 74 to 78 % fidelity, below the 90 % target.
* **Fairness needs no extra term.** The Jain index is 0.94 to 0.96 without one.

## 2. The four sets of days

All use households that were never used in training.

| Set | Days | Why |
|---|---|---|
| London validation weekdays | 36 | the set the reward was chosen on |
| London weekend days, same window | 14 | **never used for any choice** |
| London, the other winter (every second weekday) | 39 | **never used for any choice**; the calendar days were in training, the homes were not |
| Australia, all validation weekdays | 66 | no retraining; 62 households |

For each set the fixed timetable was rebuilt on training homes and training days of the same
kind, and the perfect-foresight optimum was solved for every day.

## 3. The main table: ten seeds

Peak cut in % (mean over days of the seed average), with the share of the optimum.

| Controller | Seeds | London validation | London weekends | London, other winter | Australia |
|---|---|---|---|---|---|
| Best plan, peak only | | 14.69 | 15.78 | 15.51 | 16.89 |
| **IPPO** (independent learners) | 10 | **12.81** (87 %) | **13.64** (86 %) | **13.41** (86 %) | **12.36** (73 %) |
| MAPPO, one network per agent | 10 | 12.36 (84 %) | 13.17 (83 %) | 12.96 (84 %) | 11.69 (69 %) |
| MAPPO, shared network | 10 | 11.88 (81 %) | 13.09 (83 %) | 12.33 (80 %) | 12.20 (72 %) |
| Constrained MAPPO (voltage) | 10 | 10.31 (70 %) | 10.71 (68 %) | 11.02 (71 %) | 11.51 (68 %) |
| Fixed timetable | | 12.36 (84 %) | 13.57 (86 %) | 12.99 (84 %) | 7.40 (44 %) |
| Rule + shield | | 7.06 (48 %) | 8.04 (51 %) | 7.21 (46 %) | 7.53 (45 %) |

95 % bootstrap intervals over days are about ± 0.5 to 0.7 points in London and ± 1.0 in
Australia.

Low-voltage half-hours per day:

| Controller | London validation | London weekends | London, other winter | Australia |
|---|---|---|---|---|
| No control | 6.58 | 7.14 | 5.67 | 5.44 |
| IPPO | 0.46 | 1.61 | 0.69 | 2.69 |
| MAPPO, shared network | 0.54 | 0.69 | 1.02 | 2.16 |
| MAPPO, one network per agent | 0.56 | 1.34 | 0.92 | 2.47 |
| Constrained MAPPO (voltage) | 1.04 | 1.59 | 1.56 | 2.31 |
| Fixed timetable | 0.92 | 1.43 | 0.87 | 3.33 |
| Best plan, voltage first | 0.28 | 0.50 | 0.46 | 1.68 |

## 4. What the criticism asked, and what was found

### 4.1 "Three seeds"

Ten seeds now. Seed means on the London validation days:

| Controller | Lowest seed | Highest seed | 95 % half-width of the mean over seeds |
|---|---|---|---|
| IPPO | 12.71 | 12.93 | ± 0.06 |
| MAPPO, shared network | 11.75 | 12.10 | ± 0.08 |
| MAPPO, one network per agent | 11.80 | 12.68 | ± 0.19 |
| Constrained MAPPO | 9.67 | 11.30 | ± 0.44 |

The spread between seeds is far smaller than the differences between methods. Across all
9,920 evaluated policy-days, no policy made the peak higher than without control.

### 4.2 "The validation days were used to choose the reward"

The two fresh London sets give the same picture as the validation set.

| Controller | Share of optimum: validation | weekends (fresh) | other winter (fresh) |
|---|---|---|---|
| IPPO | 87 % | 86 % | 86 % |
| MAPPO, shared network | 81 % | 83 % | 80 % |
| MAPPO, one network per agent | 84 % | 83 % | 84 % |

There is no sign that choosing the reward on the validation days inflated the numbers.

### 4.3 The comparison of learners

Paired over days, seed averages. Positive means the first is better.

| Comparison | London validation | Weekends | Other winter | Australia |
|---|---|---|---|---|
| IPPO − MAPPO shared | +0.94 (34 of 36 days) | +0.54 (11 of 14, p = 0.14) | +1.08 (39 of 39) | +0.16 (44 of 66, p = 0.04) |
| MAPPO per-agent − MAPPO shared | +0.48 (30 of 36) | +0.08 (p = 0.30) | +0.63 (38 of 39) | −0.51 (p = 0.10) |
| IPPO − MAPPO per-agent | +0.45 (36 of 36) | +0.47 (14 of 14) | +0.45 (39 of 39) | +0.67 (52 of 66) |
| IPPO − fixed timetable | +0.45 (18 of 36, p = 0.08) | +0.07 (p = 0.63) | +0.42 (23 of 39, p = 0.06) | **+4.96 (61 of 66)** |

Where no p-value is shown, Wilcoxon p < 0.001.

* **IPPO is first on every set.** The December finding was "no clear benefit from the shared
  critic". With the corrected reward and ten seeds it is sharper: the shared critic costs about
  one point on London weekdays.
* **One network per agent helps at home and hurts in transfer**, as in the three-seed result.
* **Against the timetable:** level in London (three sets, never significantly different), far
  ahead in Australia. IPPO has fewer low-voltage half-hours than the timetable on the
  validation days (−0.46, p < 0.001) and the other winter (−0.19, p = 0.008), not on weekends
  (+0.18, p = 0.51).

### 4.4 Safety: the voltage constraint

Constrained MAPPO (voltage and loading as Lagrangian constraints) against MAPPO, same reward:

| | London validation | Weekends | Other winter | Australia |
|---|---|---|---|---|
| Peak cut | −1.57 (0 of 36 days) | −2.39 (0 of 14) | −1.31 (0 of 39) | −0.70 (13 of 66) |
| Low-voltage half-hours per day | **+0.50** | **+0.90** | **+0.54** | +0.15 |

**The constraint lowers the peak cut and increases the low-voltage half-hours.** The Month 5
result (zero violations at no peak cost, on the 14-bus grid) does not carry over. On the feeder,
cutting the peak well is what protects the voltage; the constrained learner cuts it less well.
The lowest low-voltage count comes from the unconstrained learners (0.46 to 0.56 per day).
None reaches the voltage-first plan (0.28).

### 4.5 Fairness

| Controller | Jain index of the curtailed fraction (validation) |
|---|---|
| Best plan, peak only | 0.72 |
| IPPO | 0.936 |
| MAPPO, shared network | 0.964 |
| MAPPO + fairness term (weight 2.0, 5 seeds) | 0.965 |
| Fixed timetable | 0.976 |

The fairness term changes the peak cut by +0.03 points (p = 0.07) and the Jain index by 0.001.
**Every learner is far above the 0.85 gate without it.** The perfect-foresight plan is the
unfair one. Fairness between income groups in the sense of Month 4 was not re-examined.

### 4.6 A cost on curtailment

The learners switch off 5.7 % of the day's energy; the best plan 2.1 %. A convex cost on
curtailment (the comfort term) was added to MAPPO with a shared network, five seeds.

| Weight | Energy switched off | London validation | Weekends | Other winter | Australia |
|---|---|---|---|---|---|
| 0 (reference) | 5.7 % | 11.88 | 13.09 | 12.33 | 12.20 |
| 0.03 | 5.1 % | +0.25 | +0.38 | +0.24 | −0.47 |
| 0.10 | 4.0 % | +0.41 | +0.05 (p = 0.58) | +0.62 | −0.52 |

A small gain in London and a small loss in transfer. IPPO switches off 4.2 % without any such
cost. This term is not what separates the learners from the optimum.

### 4.7 Privacy

Three seeds each, 600,000 steps, small network (64, 64), same data volume.

| Controller | London validation | Seed means | Australia |
|---|---|---|---|
| Centralised IPPO (reference) | 12.91 | 12.89 to 12.94 | 12.21 |
| Federated averaging | 10.59 | 9.68 to 11.08 | 11.35 |
| Federated + privacy, ε = 1 per household-day | 9.33 | 7.68 to 11.70 | 8.93 |

* **Federation costs 2.3 points here** (0 of 36 days better). On the 14-bus grid it cost 0.9.
* **Privacy at ε = 1 costs another 1.3 points and is unstable:** one seed reaches 11.7 %, two
  stay below 8 %.
* Public pre-training, which closed the gap in Month 7, was not tried here. The Month 7 claim
  "ε = 1 with all targets met" is not shown on the feeder.

### 4.8 Explanations

Exact Shapley values over 15 feature groups, 300 decisions per policy, three seeds of MAPPO with
a shared network (`results/explain_dec/tables`).

| | Month 8, 14-bus controller | Corrected controller (3 seeds) |
|---|---|---|
| Decisions reproduced by the top 5 groups | 94.3 % | 74 to 78 % |
| Same, decisions that differ from the default | 87.1 % | 60 to 66 % |
| Groups needed for 90 % | at most 5 | 10 to 12 |

**The 90 % fidelity target is not met.** The corrected controller's decisions vary more (61 to
65 % differ from the default action) and depend on more inputs. Main drivers: time of day
(21 points), income group (12 to 13), total feeder load (8 to 10), household identity (6 to 7).
The sanity checks pass (efficiency, shield, randomisation); KernelSHAP agrees with the exact
values (r = 0.93 to 0.99).

## 5. The criticisms, after this batch

| Criticism of 10 December | State |
|---|---|
| Three seeds | **Closed.** Ten seeds for the four main learners |
| Validation days used to choose the reward | **Closed for London.** Two fresh sets agree. The test split is still locked |
| Australian result on every third day | **Partly.** All 66 days now; still 62 households |
| Level with a timetable is not a victory | **Unchanged in London** (level on three sets). Clear in Australia (+5.0 points on 66 days) |
| Fairness, safety, privacy, explanations not shown on the new setting | **Measured.** Fairness holds. The constraint, the privacy result and the explanation target do not carry over |
| One feeder, one family of learners | **Open** |
| Flexible share is an assumption | **Open** |

## 6. What this means for January

* **Headline controller:** independent learners with the comfort shield and the daily-peak
  reward. 86 to 87 % of a proven optimum on unseen London homes, 73 % on Australian homes.
* **Say plainly what did not carry over.** The constraint, the privacy cost and the explanation
  fidelity are honest negative results on a harder setting. They are findings, not failures to
  hide.
* **Three questions are now sharper than before:** why a shared critic hurts, why the
  constraint raises the low-voltage count, and whether public pre-training rescues privacy on
  the feeder.

## 7. Limits

* One feeder, one country for training, one family of learners (all are PPO variants).
* The other-winter set shares its calendar days with training. Its homes are unseen.
* Privacy and explanation checks have three seeds. The explanation study used the shared-network
  MAPPO, not IPPO.
* The flexible share is the assumed 15 / 25 / 35 % pattern throughout.
* The fixed timetable is built from 12 training days of the matching kind.
* The choice of IPPO as headline is itself made on these four sets. They agree with each other,
  but only the locked test split is untouched by every choice.

## 8. How to reproduce

```bash
bash scripts/run_december_plan.sh 12          # 64 runs
# baselines and optimum on the three extra sets (once):
python experiments/feeder_benchmark.py --split val --time-limit 20 --tag base_weekend \
    --set "data={source: lcl_daily, path: null, population: 0, split: val, cluster_size: 40, flex_shares: null, day_kind: weekend}"
python experiments/feeder_benchmark.py --split val --time-limit 20 --stride 2 --tag base_trainwin \
    --set "data={source: lcl_daily, path: null, population: 0, split: val, cluster_size: 40, flex_shares: null, days_of: train}"
python experiments/feeder_benchmark.py --split val --time-limit 20 --tag base_ausgrid66 \
    --set "data={source: ausgrid, path: null, population: 0, split: val, cluster_size: 15, flex_shares: null}"
bash scripts/evaluate_december_plan.sh        # writes results/tables/dec_stats_*.csv
python experiments/explain_policy.py --out results/explain_dec \
    --runs results/runs_gap/mappo/seed0_runmax results/runs_gap/mappo/seed1_runmax results/runs_gap/mappo/seed2_runmax
```
