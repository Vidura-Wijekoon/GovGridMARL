# Data and stack revision (9 December 2026)

Status: proposal for the supervisor. Nothing here has been reviewed or signed off, and nothing
is committed. All earlier results stay as they were; every change is an addition.

This report answers one question from the examiner-style review of the project
(`docs/video/GovGridMARL_critique.mp4`): do the real data and the software stack have to change
to fix the core problems the review named? It records what was found, what was changed, the new
results, and what is still open.

## 1. Summary

* **The stack is sound.** No package was replaced or added. pandapower already ships
  distribution feeders, and SciPy already ships a mixed-integer solver (HiGHS).
* **The real data was badly under-used.** The London trial holds 168 million readings. The
  experiments used one average day per household, with synthetic day-to-day variation.
* **Five changes were made:** real days with a locked test split, a second real dataset
  (Australia), a distribution feeder, a perfect-foresight upper bound, and a fixed-timetable
  baseline.
* **The 15 % peak target sits at the physical ceiling on real days.** The proven upper bound
  on the London validation days is 14.9 %.
* **The learners do not beat a fixed timetable on London days.** On 36 validation days they
  reach 9.1 to 9.3 % (62 % of the optimum). A timetable built once on training days reaches
  12.4 % (84 %).
* **On Australian homes the order reverses.** The London-trained policies reach 10.7 to 11.1 %
  (again 62 % of the optimum) without retraining. The timetable reaches 8.5 % (48 %). The
  Australian sample is small, so this needs confirmation.
* **The shared critic and the safety constraint show no clear benefit** over independent
  learners with a comfort shield, on a network where both could matter.
* **Flexibility decides the result.** With the flexibility households actually delivered under
  a price signal, the ceiling falls from 15 % to 7 %.

## 2. What the audit found

| Item | Finding |
|---|---|
| Low Carbon London (LCL) | 796 MB archive, 167.9 million half-hourly readings, 5,566 households, Nov 2011 to Feb 2014, with income group (ACORN) and tariff arm. Was reduced to `lcl_profiles.npz`: one mean 2013 winter weekday per household (5,402 × 48). Day variation was then drawn at random (lognormal σ 0.10 plus 5 % noise). |
| Flexible share | 15 / 25 / 35 % for low / middle / high income. An assumption from the literature and one French house. No measurement from the study households supported it. |
| Individual household (France) | One house, three sub-meters. Used only to motivate the flexible share. |
| REDD, UK-DALE | Loaders exist, files were never downloaded. Five to six houses each. Not needed. |
| Test days | 20 protocol days on the training population, looked at after every experiment. |
| Network | IEEE 14 and 118: transmission grids. Homes are about 8 % of the load, so agents cannot cause or prevent a violation. |
| Reference point | No optimum was known, so 15 % had no meaning as a target. |
| Stack | PyTorch 2.12 (CPU), PettingZoo, pandapower 3.4, Hydra, MLflow, own Newton-Raphson solver: all fit for purpose. LightSim2Grid is blocked by Application Control on this machine and disagreed with the reference on 118 buses. It is now optional. |

## 3. What was changed

### 3.1 Real days, split by home and by day

`scripts/build_lcl_daily.py` streams the raw archive into `data/processed/lcl_daily.npz`:
5,566 households × 485 days (1 Nov 2012 to 28 Feb 2014) × 48 half-hours, with tariff arm,
income group and the 2013 price signal. Build time 14 minutes.

The split is fixed in `src/govgridmarl/data/loaders.py` and documented in
`docs/evaluation_protocol.md` §8.

| | Households | Days (winter weekdays, flat-tariff homes only) |
|---|---|---|
| Train | 60 % | 1 Nov 2012 to 28 Feb 2013 (78 days) |
| Validation | 20 % | 1 Nov to 20 Dec 2013 (36 days) |
| Test | 20 % | 6 Jan to 28 Feb 2014 |

A household is in exactly one group (hash of its identifier). The test split is **locked**:
`experiments/feeder_benchmark.py` refuses it without `--final`. It has not been opened.

### 3.2 A second real dataset

`scripts/build_ausgrid_dataset.py` builds `data/processed/ausgrid_daily.npz` from the Ausgrid
solar-home data: 300 homes near Sydney, July 2010 to June 2013, half-hourly, with separate
meters for general use, a utility-switched hot-water circuit (139 homes) and rooftop solar.
Licence CC BY 3.0 AU. Ausgrid no longer hosts the files; an archive copy kept by a researcher
is used, with its SHA-256 recorded in `data/README.md`.

### 3.3 Measured flexibility

`scripts/analyse_real_flexibility.py` writes `data/processed/real_flexibility.json`.

* **Price response in London (2013 dynamic time-of-use trial).** 1,030 households on the
  changing price against 4,036 on the flat price, same income group, same half-hour.
  In high-price half-hours load fell by 5.4 % (95 % interval 4.5 to 6.1). By income group:
  low 4.7 %, middle 6.1 %, high 5.3 %. In low-price half-hours load rose by 5.1 %.
* **Switchable load in Australia.** The hot-water circuit carries 24.8 % of a home's energy:
  22 %, 24 % and 27 % for small, medium and large consumers.

Both measurements say the same thing: flexibility hardly depends on the group. The steep
15 / 25 / 35 % pattern is not supported. The experiments now carry three scenarios:
*assumed* (15 / 25 / 35), *appliance-measured* (22 / 24 / 27) and *behavioural* (sized to the
5 % price response).

### 3.4 A distribution feeder

Case `feeder33` (`configs/env/feeder33.yaml`): the IEEE 33-bus feeder (Baran and Wu), radial,
12.66 kV, 32 load buses, one agent per bus. Homes per agent follow the nominal bus load, so
that the mean-day coincident residential peak is 1.9 MW (about 2,400 to 2,700 homes, 26 to 293
per agent). Homes are about 70 % of the load.

* The project's own solver agrees with pandapower to 2.5e-9 per unit on random load cases.
  One solution takes 0.42 ms.
* 1.9 MW was chosen from a scan without control: 1.7 MW gives 0.9 low-voltage half-hours per
  day, 1.9 MW gives 6.6, 2.1 MW gives 9.9.

### 3.5 Upper bound and timetable baseline

`src/govgridmarl/baselines/optimal.py`:

* `optimal_plan`: perfect-foresight mixed-integer program (one-hot curtailment levels, rebound,
  comfort limits, optional linearised voltage limits). The solver's dual bound is a proof that
  no comfort-safe controller can cut that day's peak by more.
* `fixed_schedule`: the best single timetable for a set of training days, applied unchanged to
  new homes and days behind the comfort shield.

### 3.6 Statistics

`src/govgridmarl/evaluation/stats.py` gained the interquartile mean, a stratified bootstrap
interval, Holm correction and an upper limit for zero observed events.
`experiments/feeder_summary.py` writes the summary table used below.

## 4. Results

### 4.1 The original setting, read against the optimum

IEEE 14, 20 protocol days (`results/tables/revision_ieee14_bound.csv`).

| Population | Best possible | Learners | Share |
|---|---|---|---|
| Synthetic, population 42 | 21.8 % | about 15.5 % | 71 % |
| London, mean-day clusters | 15.8 % | 11.5 % | 73 % |

### 4.2 Feeder, London validation: 36 real days, unseen homes

`results/tables/feeder_val_stats.csv`. Learners: 3 seeds, 200,000 steps each, trained on the
training homes and days. Intervals are bootstrap intervals over days.

| Controller | Peak cut % | 95 % interval | Share of optimum | Low-voltage half-hours / day | Days without low voltage (learners: in all three seeds) | Jain (fraction) |
|---|---|---|---|---|---|---|
| No control | 0.0 | | | 6.58 | 3 % | 1.00 |
| Rule | 7.5 | 5.8 to 9.1 | 51 % | 1.28 | 39 % | 1.00 |
| Rule + shield | 7.1 | 5.5 to 8.5 | 48 % | 1.61 | 36 % | 1.00 |
| IPPO + shield | 9.1 | 8.7 to 9.5 | 62 % | 1.81 | 36 % | 0.96 |
| MAPPO + shield | 9.1 | 8.7 to 9.5 | 62 % | 1.62 | 39 % | 0.96 |
| MAPPO-Lagrangian + shield | 9.3 | 8.9 to 9.6 | 63 % | 1.47 | 31 % | 0.96 |
| **Fixed timetable** | **12.4** | 11.9 to 12.7 | **84 %** | **0.92** | 47 % | 0.98 |
| Best plan, peak only | 14.7 | 14.2 to 15.2 | 100 % | 2.64 | 28 % | 0.72 |
| Best plan, voltage first | 14.1 | 13.3 to 14.9 | 96 % | 0.28 | 89 % | 0.76 |

Proven upper bound of the peak cut: 14.85 % (mean of 36 days; single days 12.1 to 17.5 %).

What the table says:

* **The 15 % target is at the ceiling.** No controller can reach it on these days.
* **The timetable beats every learner.** Mean difference 3.1 to 3.3 points; the timetable is
  better on 35 or 36 of the 36 days (Wilcoxon signed-rank, Holm-adjusted p < 0.001).
* **The learners curtail more energy for less effect:** 5.3 % of the day's energy, against
  2.8 % for the timetable and 2.1 % for the optimum.
* **The learners are safe in the worst case, the rule is not.** The rule raises the peak on 5
  of 36 days (worst day −4.9 %) and breaks a comfort limit 10 times a day without the shield.
  No learner raised the peak on any of 324 policy-days (worst single policy-day +5.9 %, worst
  day of the seed average +6.3 %). The 2-point lead of
  the learners over the rule in the mean is not significant (p = 0.13).
* **Shared critic:** MAPPO minus IPPO is −0.02 points of peak cut (p = 0.53) and −0.19
  low-voltage half-hours per day (p = 0.008, uncorrected).
* **Safety constraint:** MAPPO-Lagrangian minus MAPPO is +0.18 points (p = 0.03, uncorrected)
  and −0.15 low-voltage half-hours per day (p = 0.16).
* **Voltage:** every controller removes most low-voltage half-hours. The learners (1.5 to 1.8
  per day) are worse than the timetable (0.9). Only the voltage-first plan comes near zero.
* **Fairness:** the optimum is the least even (Jain 0.72). The lowest peak and an even burden
  pull in different directions.
* **Seeds agree:** seed means 8.8 to 10.1 %. In-training evaluation ended at 7.8 to 9.5 %, so
  there is no sign of over-fitting to the training homes.

### 4.3 Flexibility scenarios

Feeder, 12 validation days (`results/tables/revision_flex_scenarios.csv`).

| Scenario | Flexible share of energy | Upper bound of peak cut | Voltage-first plan | Low-voltage half-hours / day: none, then plan |
|---|---|---|---|---|
| Assumed | 28.3 % | 15.3 % | 14.9 % | 6.25, then 0.25 |
| Appliance-measured | 26.4 % | 14.9 % | 14.2 % | 6.25, then 0.50 |
| Behavioural | 9.3 % | 6.9 % | 5.8 % | 6.25, then 4.08 |

The two shapes of the flexible share give almost the same ceiling. Its size decides everything.

### 4.4 Australian homes

Feeder, every third Ausgrid validation day (22 days, June to August 2012), 62 households used
for nothing else (`results/tables/feeder_val_ausgrid_stats.csv`). The learners are the
London-trained policies, applied without retraining. The timetable was built on Australian
training days. Optimiser time limit 20 s per plan; the bound stays valid.

| Controller | Peak cut % | 95 % interval | Share of optimum | Low-voltage half-hours / day |
|---|---|---|---|---|
| No control | 0.0 | | | 5.09 |
| Fixed timetable | 8.5 | 5.9 to 11.1 | 48 % | 3.64 |
| Rule + shield | 8.8 | 6.9 to 10.7 | 50 % | 2.95 |
| IPPO + shield | 10.7 | 9.3 to 12.1 | 61 % | 2.88 |
| MAPPO + shield | 10.9 | 9.5 to 12.2 | 61 % | 2.77 |
| MAPPO-Lagrangian + shield | 11.1 | 9.7 to 12.5 | 63 % | 2.65 |
| Best plan, voltage first | 17.0 | 15.4 to 18.6 | 96 % | 1.95 |
| Best plan, peak only | 17.7 | 16.4 to 19.0 | 100 % | 4.09 |

Proven upper bound: 17.9 %.

* **The policies transfer.** They reach 61 to 63 % of the optimum, the same share as in London,
  on homes from another country that they never saw. No learner raised the peak on any of 198
  policy-days (worst single policy-day +5.8 %, seed average +6.1 %).
* **Here the learners beat the timetable:** by 2.2 to 2.6 points, on 15 to 17 of the 22 days
  (Wilcoxon p = 0.003 to 0.013; 0.014 to 0.038 after Holm correction), and with 0.8 to 1.0
  fewer low-voltage half-hours per day.
* **The timetable does not generalise here.** It reached 16.0 % on its own 12 training days and
  8.5 % on validation days, with 7 of 22 days below 3 %.
* **Probable reason, not tested:** the days are less regular. The validation pool is 62
  households, repeated to fill 1,360 homes, so the feeder load is lumpier than it would be with
  1,360 different homes. This flatters an adaptive controller against a timetable.
* **Reading across both countries:** a timetable wins when the days repeat (London, 838
  households in the pool) and loses when they do not. The learners hold a steady 62 %.

## 5. What is fixed, and what is open

| Problem named by the review | Status | Note |
|---|---|---|
| Transmission grid | Fixed | 33-bus feeder, validated |
| Real data as one average day | Fixed | real days, two countries |
| No upper bound | Fixed | perfect-foresight optimum with proof |
| Test days reused | Fixed | home and day split, locked test |
| Weak baselines | Partly | timetable and optimum added; no learner from another family |
| Flexible share assumed | Partly | measured two ways; still a scenario, no device model |
| Three seeds | Open | still three |
| Privacy and explanations | Open | Months 7 and 8 ran on the 14-bus setting only |

### The new central question

**Answered on 10 December: see `timetable_gap.md`.** The learners were optimising the squared
load of every half-hour, not the daily peak. With a reward equal to the fall of the daily peak
the same learner reaches 11.9 % on the London validation days (81 % of the optimum) and 13.1 %
on Australian homes. The text below is the state of 9 December.

Why does a fixed timetable beat the learners on regular (London) days, when the learners hold
the same 62 % of the optimum in both countries? Three hypotheses, none tested yet:

1. **Too little training.** 200,000 steps for 32 agents. The convergence flag was set, but a
   plateau at this budget is not proof.
2. **No taking of turns.** All agents share one policy. Staggering the rebound across agents may
   need agent-specific inputs or policies.
3. **A different objective.** The learners optimise peak, cost and comfort. The timetable
   optimises the peak alone.

### Remaining work, in order

1. One experiment per hypothesis above.
2. A learner from another family (value-based, for example QMIX through BenchMARL), and ten
   seeds.
3. A physical device model (water heater with a tank, heating) in place of the flexible share.
4. The privacy and explanation chapters on the feeder.
5. Open the test split once, for the final table.

## 6. Limits

* Three seeds and 200,000 steps per learner. One feeder. Validation days only.
* The Australian validation pool is 62 households and 22 of its 66 days were evaluated.
* The flexible share is a scenario in all three variants.
* The Australian income group is a proxy (consumption tercile). The dataset has no income data.
* A London reading is placed in the half-hour of its time stamp. If the meters stamp the end of
  the interval, loads and prices are offset by one slot, which would move the price-response
  estimate slightly. This has not been checked against the trial documentation.
* The voltage-first plan uses a linearised voltage model. Its plans were re-run through the
  full power flow, and the reported numbers come from that re-run.
* The timetable was built on 12 training days. A different choice of days may change it.

## 7. How to reproduce

```bash
python scripts/build_lcl_daily.py                 # 14 min
python scripts/build_ausgrid_dataset.py
python scripts/analyse_real_flexibility.py
python experiments/optimal_bound.py
python experiments/feeder_benchmark.py --split val --tag baselines
python experiments/flex_scenarios.py
bash scripts/run_revision_feeder.sh               # 9 runs, about 3.5 hours on this machine
python experiments/feeder_benchmark.py --split val --runs results/runs_feeder --no-oracle --tag learners
python experiments/feeder_summary.py
python experiments/feeder_benchmark.py --split val --stride 3 --time-limit 20 --runs results/runs_feeder \n    --set "data={source: ausgrid, path: null, population: 0, split: val, cluster_size: 15, flex_shares: null}" --tag ausgrid
python experiments/feeder_summary.py --tags ausgrid --out feeder_val_ausgrid_stats
python scripts/revision_dashboard.py              # http://127.0.0.1:8765
```

Tests: `pytest` gives 88 passed (9 Dec 2026, 18:53), 10 of them in `tests/test_revision.py`.
