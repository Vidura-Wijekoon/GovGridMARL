# Why the fixed timetable beat the learners (10 December 2026)

Status: proposal for the supervisor. Not reviewed, not committed. Validation split only; the
locked test split was not touched.

The revision of 9 December (`data_and_stack_revision.md`) left one question open. On 36 real
London days the learners cut the peak by 9.1 %, while a timetable built once on training days
cut it by 12.4 %. Three explanations were named. This report tests them with 18 training runs
(six variants, three seeds each).

## 1. Answer

**The learners were given the wrong goal.** The December reward pays for lowering the squared
load in every half-hour. The metric, and the timetable, count only the day's highest
half-hour. The learners did well at what they were asked: they score higher than the timetable
and higher than the optimum on their own reward. They spend their comfort allowance all day,
and only 37 % of what they curtail falls in the peak window.

A reward that equals the fall of the day's actual peak closes the gap:

| Controller (3 seeds, MAPPO + shield) | London, 36 days: peak cut % | Share of optimum | Low-voltage half-hours / day | Australia, 22 days, no retraining: peak cut % |
|---|---|---|---|---|
| December reward | 9.07 (8.67 to 9.47) | 62 % | 1.62 | 10.86 |
| Daily-peak reward | 11.89 (11.37 to 12.41) | 81 % | 0.55 | 13.13 |
| Daily-peak reward, one network per agent | **12.46** (11.90 to 13.01) | **85 %** | 0.54 | 12.18 |
| Fixed timetable | 12.36 (11.95 to 12.74) | 84 % | 0.92 | 8.51 |
| Best plan, peak only | 14.69 (14.22 to 15.16) | 100 % | 2.64 | 17.68 |

* **The goal explains 2.8 of the 3.3 points.** Same network, same training, only the reward
  changed. The new learner is better than the December learner on 36 of 36 days.
* **With one network per agent the learner is level with the timetable in London** (+0.10
  points, better on 15 of 36 days, p = 0.77) and has fewer low-voltage half-hours (0.54 against
  0.92 per day, p = 0.005). The reward contains no voltage term.
* **On Australian homes every daily-peak learner beats the timetable** by 3.7 to 4.9 points,
  without retraining.
* **More training does not help.** One network per agent does not help under the old reward.

## 2. The three hypotheses

| | Hypothesis | Test | Verdict |
|---|---|---|---|
| 1 | Too little training | 400,000 more steps on the December runs (600,000 in total) | **Rejected.** 9.18 % against 9.07 % (p = 0.21) |
| 2 | Agents cannot take turns with one shared network | One network per agent | **No effect under the old reward** (9.13 %, p = 0.46). **+0.57 points once the goal is right** (p < 0.001), but worse transfer |
| 3 | The learners optimise a different goal | Score everyone on the training reward; retrain on the true goal | **Confirmed.** +2.82 points |

One correction to the video of 9 December. It said the agents have "one policy" and might need
agent-specific inputs. The shared network already receives the identity of each agent as an
input (`ppo_core.py`, `id_dim`). The test of hypothesis 2 is therefore separate networks.

## 3. Hypothesis 3: a different goal

### 3.1 Diagnostic without training

`experiments/timetable_gap.py` replays every controller on the 36 validation days in an
environment that carries the December training reward (peak 1.0, cost 0.5, comfort 0.1,
fairness 2.0, quadratic peak term).

| Controller | Peak cut % | Training reward | of which: squared-load term | cost | comfort | fairness | Energy curtailed | Share of it in the peak window | Half-hours with action |
|---|---|---|---|---|---|---|---|---|---|
| MAPPO, December reward | 9.07 | **2.33** | 2.48 | 1.51 | −1.46 | −0.20 | 5.3 % | 37 % | 48 |
| IPPO, December reward | 9.09 | **2.40** | 2.47 | 1.49 | −1.45 | −0.11 | 5.3 % | 37 % | 48 |
| Fixed timetable | 12.36 | 1.38 | 1.57 | 0.92 | −1.00 | −0.11 | 2.8 % | 80 % | 12 |
| Best plan (12 days) | 14.26 | 0.90 | 1.07 | 0.65 | −0.56 | −0.26 | 2.0 % | 95 % | 10 |

The peak window is every half-hour whose uncontrolled load is at least 90 % of the day's peak
(6.9 half-hours on average).

* **The ranking by training reward is the reverse of the ranking by peak cut.** The learners
  are not under-trained. They are solving a different problem.
* **The squared-load term rewards action everywhere.** With a rebound of 50 %, any curtailment
  lowers the sum of squared loads, so the learners act in all 48 half-hours.
* **The comfort allowance is finite.** What is spent at 9 in the morning is not available at
  7 in the evening. The learners remove 0.57 MWh inside the peak window; the timetable 0.75 MWh.

![When each controller curtails](figures/timetable_gap_timing.png)

### 3.2 Retraining on the true goal

Three variants, three seeds each, 200,000 steps, same network, same shield.

* **3a, peak term only:** the December reward without its cost, comfort and fairness terms.
  The squared-load form stays.
* **3b, daily-peak reward:** new option `peak_form: runmax` in `GridMARLEnv`. The reward of a
  step is the rise of the uncontrolled running maximum minus the rise of the controlled
  running maximum. Over a day it sums exactly to the reduction of the daily peak. Each agent's
  difference reward uses its own counterfactual running maximum, so its credits sum to
  N × (daily peak without its actions − daily peak). Both identities are tested in
  `tests/test_revision.py::test_runmax_reward_sums_to_the_daily_peak_reduction`.
* **3c, daily-peak reward without discounting** (γ = 1 instead of 0.99).

| Variant | Peak cut % | 95 % interval | Seed means | Low-voltage half-hours / day | Against December MAPPO |
|---|---|---|---|---|---|
| December reward | 9.07 | 8.67 to 9.47 | 9.01, 9.09, 9.11 | 1.62 | |
| 3a, peak term only | 8.00 | 7.66 to 8.33 | 8.32, 7.90, 7.77 | 2.07 | −1.07 points, better on 4 of 36 days |
| **3b, daily-peak reward** | **11.89** | 11.37 to 12.41 | 11.93, 11.79, 11.94 | 0.55 | **+2.82 points, better on 36 of 36 days** |
| 3c, daily-peak, no discounting | 11.99 | 11.47 to 12.51 | 12.12, 11.93, 11.93 | 0.51 | +2.92 points |

* **It is the form of the peak term that matters, not the extra terms.** Removing cost, comfort
  and fairness makes the result worse (3a). Replacing the squared load by the daily peak adds
  2.8 points (3b).
* **No policy made the peak higher on any day.** Worst day of 3b: +8.8 % (timetable +9.4 %).
* **Discounting is a minor factor.** The daily-peak learner also curtails at midnight and on
  the morning rise (see the figure), which discounting encourages. Removing it adds 0.1 points
  in London and 0.3 points in Australia. It is not what separates the learner from the optimum.

## 4. Hypotheses 1 and 2

Both keep the December reward unless stated.

| Variant | Validation peak cut % | 95 % interval | Seed means | Comparison |
|---|---|---|---|---|
| December MAPPO (200,000 steps, shared network) | 9.07 | 8.67 to 9.47 | 9.01, 9.09, 9.11 | |
| 1, longer training (600,000 steps) | 9.18 | 8.70 to 9.66 | 9.22, 9.02, 9.31 | +0.11 points, p = 0.21 |
| 2, one network per agent | 9.13 | 8.75 to 9.49 | 9.01, 9.25, 9.12 | +0.06 points, p = 0.46 |
| 3b, daily-peak reward, shared network | 11.89 | 11.37 to 12.41 | 11.93, 11.79, 11.94 | |
| 2 + 3b, daily-peak reward, one network per agent | 12.46 | 11.90 to 13.01 | 12.68, 12.30, 12.39 | +0.57 points over 3b, better on 34 of 36 days, p < 0.001 |

* **Hypothesis 1 is rejected.** Three times the training gives the same result. The in-training
  check stayed between 7.4 and 8.3 % for all 260 updates.
* **Hypothesis 2 depends on the goal.** Under the old reward, separate networks change nothing.
  Under the daily-peak reward they add 0.57 points in London.
* **Separate networks transfer less well.** On Australian homes the shared network reaches
  13.1 % and the separate networks 12.2 % (−0.96 points, p = 0.06). Under the old reward the
  loss is 0.76 points (p < 0.001). A network per agent fits the homes at its own bus.

## 5. Australian homes

Every third Ausgrid validation day (22 days), 62 households, policies trained on London homes
only, no retraining. The timetable was built on Australian training days.

| Controller | Peak cut % | 95 % interval | Share of optimum | Low-voltage half-hours / day |
|---|---|---|---|---|
| Fixed timetable | 8.51 | 5.95 to 11.13 | 48 % | 3.64 |
| MAPPO, one network per agent, December reward | 10.10 | 8.81 to 11.37 | 57 % | 2.95 |
| MAPPO, peak term only | 10.19 | 8.65 to 11.72 | 58 % | 2.79 |
| MAPPO, December reward | 10.86 | 9.50 to 12.21 | 61 % | 2.77 |
| MAPPO, December reward, 600,000 steps | 11.26 | 9.79 to 12.74 | 64 % | 2.80 |
| MAPPO, daily-peak reward, one network per agent | 12.18 | 10.68 to 13.71 | 69 % | 2.65 |
| **MAPPO, daily-peak reward** | **13.13** | 11.24 to 15.03 | **74 %** | **2.26** |
| MAPPO, daily-peak reward, no discounting | 13.42 | 11.53 to 15.31 | 76 % | 2.30 |
| Best plan, peak only | 17.68 | 16.38 to 18.99 | 100 % | 4.09 |

The daily-peak learner beats the timetable on 21 of 22 days (+4.6 points, p < 0.001) and the
December learner on 20 of 22 (+2.3 points). The caution of the revision report still holds:
the Australian validation pool is small, and its days are lumpier than on a real feeder.

## 6. What this changes

* **The December result was an artefact of the reward, not a limit of learning.** The headline
  becomes: 81 to 85 % of the optimum on unseen London homes and 69 to 76 % on Australian homes
  without retraining, against 84 % and 48 % for a fixed timetable.
* **The learner is the only controller that is good in both countries.**
* **There is a real design choice between two learners.** One network per agent is best at
  home (London). One shared network transfers best (Australia).
* **Earlier chapters used the same squared-load reward.** The fairness, safety and privacy
  results of Months 4 to 8 were obtained with it. They should be repeated with the daily-peak
  reward before the comparison of methods is final.
* **The shared-critic and constraint comparisons should be repeated too.** "No clear benefit"
  was measured under the old reward.
* **Still 15 % below the optimum.** The learner spends 5.3 to 5.7 % of the day's energy where
  the optimum spends 2.1 %. A small cost on curtailed energy is the obvious next test.

## 7. Limits

* Three seeds, 200,000 steps, one feeder, validation days only.
* The daily-peak reward and the choice between shared and separate networks were made after
  looking at validation results. The 36 validation days have now been used for design choices,
  so 11.9 and 12.5 % are not untouched estimates. The locked test split remains untouched for
  that purpose.
* The fairness term is switched off in the daily-peak variants. The Jain index stays at 0.96,
  but fairness was not optimised.
* The machine was slow during these runs (power profile, other software). This affects run
  time only.

## 8. How to reproduce

```bash
python experiments/timetable_gap.py --runs results/runs_feeder --oracle-days 12 --tag dec
bash scripts/run_timetable_gap.sh 0 1 2            # VARIANTS="long sep peakonly runmax sep_runmax runmax_g1"
python experiments/feeder_benchmark.py --split val --runs results/runs_gap --no-oracle --tag gap
python experiments/feeder_summary.py --tags baselines learners gap --out feeder_val_gap_stats
python experiments/feeder_benchmark.py --split val --stride 3 --no-oracle --runs results/runs_gap \
    --set "data={source: ausgrid, path: null, population: 0, split: val, cluster_size: 15, flex_shares: null}" --tag ausgrid_gap
python experiments/timetable_gap.py --runs results/runs_feeder results/runs_gap --oracle-days 12 --tag all
python experiments/timetable_gap_figure.py --tag all --methods schedule mappo_mask mappo_runmax oracle_peak
```

Run at most 12 training processes at once on a 32 GB machine (0.5 GB each).
