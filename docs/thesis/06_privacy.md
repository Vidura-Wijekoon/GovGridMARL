# Chapter 6 — Privacy: federated learning and differential privacy (draft, task m7-t14)

*Scope: federated structure and FedAvg (m7-t1 to t3), DP-SGD, accounting and tuning (m7-t4 to t6), privacy-utility trade-off and benchmark (m7-t7, t8), attacks and leakage reduction (m7-t9, t10), retained performance and statistics (m7-t11, t12). Numbers from `results/tables/month7_*.csv`, 3 December 2026, reference population 42, 20 protocol days, three seeds unless stated.*

## 6.1 What is protected, and from whom

The controllers of Chapters 3 to 5 are trained centrally: one process sees every household's load, burden and action. The proposal requires that raw household data stay in the home and that what does leave it carries a formal guarantee of epsilon at most 1.0.

**Adversary.** An honest-but-curious aggregator. It follows the protocol, sees every client's model update in every round, knows the global model and the training code, and may hold auxiliary data. Secure aggregation is not assumed, so the guarantee has to hold for each update on its own.

**Privacy unit.** One household-day: the trajectory of observations, actions and rewards of one client over one simulated day. Two training sets are neighbours if they differ in one household-day. In the simulator a client is a cluster of 2,000 homes behind one profile, so the unit is strictly a cluster-day. The mechanism is the same for a single home.

**What is not protected.** The tariff, the solar forecast, the bus voltage, the maximum line loading and the aggregate residential load are published by the operator and enter every observation. The shared reward terms use the aggregate load and the mean burden. These aggregates are assumed to be released by the operator under its own rules.

## 6.2 Federated learner

MAPPO cannot be federated as it stands. Its critic is trained on the global state, which is every household's private data. The federated learner therefore uses the independent-PPO input regime: actor and critic of a household see only that household's observation and its identity. Phase 1 found IPPO and MAPPO statistically indistinguishable on this problem, so the expected price is small. It is measured again below.

One round of `FedIPPOAgent` (`src/govgridmarl/agents/fed.py`):

1. each of the 14 clients receives the global model;
2. it trains on its own trajectories of this round only: 4 epochs of clipped PPO with Adam in the non-private case, one DP-SGD step in the private case;
3. it returns the model difference;
4. the server averages the differences with equal weights (FedAvg, McMahan et al., 2017) and updates the global model.

All clients take part in every round. The rounds are simulated in one process, as declared in the scope note. Safety comes from the action mask of Section 3.7.3. The mask is computed from the household's own comfort state, is deterministic and exchanges no data, so no cost critic has to be federated.

## 6.3 Differential privacy mechanism

In the private local step the client computes the gradient of the PPO loss separately for each of its household-days (`torch.func.vmap` over 24-hour episodes), clips each to norm C = 5, sums, adds Gaussian noise with standard deviation sigma times C, and divides by the number of household-days (Abadi et al., 2016). Advantages are scaled by a fixed constant instead of batch statistics, because batch normalisation of advantages would couple the records.

A household-day is used in the single local step of one round only. The next round uses new days. Its privacy loss is therefore that of one Gaussian mechanism. The Renyi accountant (`src/govgridmarl/privacy/dp.py`; Mironov, 2017; conversion of Balle et al., 2020) gives the noise multiplier for a target epsilon at delta = 1e-5, and is cross-checked against the Opacus accountant in the tests.

| Target epsilon per household-day | 8 | 3 | 1 | 0.5 |
|---|---|---|---|---|
| Noise multiplier sigma | 0.64 | 1.49 | 4.05 | 7.67 |
| Cumulative epsilon of a client over 195 rounds | 343 | 86.7 | 21.3 | 9.6 |

The second row matters. A household that contributes a day to every round is protected at the per-day level in each round, and its total loss composes over rounds. Both numbers are logged for every run and neither replaces the other.

## 6.4 Tuning to epsilon 1 (m7-t6)

With the settings that work without noise, training at epsilon 1 did not move: twelve pilots are listed in `docs/logs/month7_log.md`. Three changes made it learn.

- **Step size.** With sigma = 4, the noise on a client's mean gradient is about as large as the signal. Plain SGD with step 0.01 to 0.1 left the policy unchanged (KL near zero). Step 0.3 learns. Step 1.0 collapses the entropy within 400,000 steps.
- **Network size.** The noise norm grows with the square root of the parameter count. Hidden layers of 64 units (12,800 parameters) are used. In the pilot, 64 units reached 14.9 % and 32 units 13.8 % at the working step size; 128 units were only tried at step sizes that did not learn.
- **Household-days per round.** 128 per client. The noise on the mean falls with this number.

The private step uses plain SGD, so that the Gaussian noise averages out linearly over rounds and over the 14 clients.

## 6.5 Results

Table 6.1. Nominal protocol days, mean and 95 % confidence half-width over three seeds.

| Configuration | epsilon per household-day | Peak reduction | Jain, relative burden | Violating hours | Seeds at 15 % or more |
|---|---|---|---|---|---|
| Centralised IPPO + mask | none | 15.97 ± 0.32 % | 0.968 | 0.000 | 3 of 3 |
| FedAvg, no noise | none | 15.04 ± 0.54 % | 0.964 | 0.000 | 2 of 3 |
| FedAvg + DP | 8 | 14.94 ± 1.67 % | 0.953 | 0.000 | 1 of 3 |
| FedAvg + DP | 3 | 14.73 ± 1.02 % | 0.954 | 0.000 | 1 of 3 |
| FedAvg + DP | 1 | 13.36 ± 3.84 % | 0.964 | 0.000 | 0 of 3 |
| FedAvg + DP | 0.5 | 13.90 ± 2.20 % | 0.950 | 0.000 | 0 of 3 |
| Rule-based + mask | n/a | 13.50 % | 0.992 | 0.000 | n/a |
| Rule-based | n/a | 15.00 % | 0.997 | 0.290 | n/a |

**Federation (m7-t3).** FedAvg loses 0.93 points of peak reduction against centralised training of the same network on the same data volume (Welch p = 0.006, Cliff's delta 1.0). Fairness and safety are unchanged. The mean still meets the 15 % target, on two of three seeds.

**Privacy (m7-t7).** At epsilon 8 and 3 the loss against non-private FedAvg is 0.10 and 0.31 points and is not significant (p = 0.82 and 0.33). At epsilon 1 it is 1.68 points, at epsilon 0.5 it is 1.14 points. With three seeds and one slow seed at epsilon 1 (11.6 %) neither difference is significant on its own (p = 0.20 and 0.15), and the two are not ordered. Every private policy at epsilon 1 or below is under the 15 % target.

**Retained performance (m7-t11).** Fairness stays at 0.95 or above and violating hours stay at zero for every configuration. Both are properties of the reward and of the mask and do not depend on how well the noisy optimiser converges. Peak reduction is the quantity that pays for privacy.

**Stress.** With 30 % of broadcasts lost, the ranking is unchanged (centralised 16.3 %, FedAvg 15.2 %, epsilon 1 13.6 %, zero violations). In the heat-wave scenario all learners keep their peak reduction within 0.5 points and the thermal overloads of Section 5.7 appear for every policy including no control.

## 6.6 Closing the gap at epsilon 1

Three remedies were tried at epsilon 1. None spends privacy budget. Same protocol, three seeds each.

Table 6.2. Peak reduction at epsilon 1 per household-day, reference population.

| Setting | Peak reduction | Jain | Violating hours | Seeds at 15 % or more |
|---|---|---|---|---|
| As first tuned (Table 6.1) | 13.36 ± 3.84 % | 0.964 | 0.000 | 0 of 3 |
| Step decay 0.99 per round | 12.40 ± 5.58 % | 0.984 | 0.000 | 0 of 3 |
| Step decay and 256 household-days per round | 14.19 ± 1.77 % | 0.964 | 0.000 | 0 of 3 |
| **Public pre-training, then private fine-tuning** | **15.07 ± 0.41 %** | 0.971 | 0.000 | 2 of 3 |
| Public pre-training only, no private data (epsilon 0) | 15.25 ± 0.16 % | 0.955 | 0.000 | 3 of 3 |
| Public pre-training, then fine-tuning at epsilon 0.5 | 14.47 ± 1.87 % | 0.938 | 0.000 | 1 of 3 |

**Step decay** hurts. Two of three seeds start learning late, and a shrinking step freezes them near the untrained level.

**More data per round** halves the noise on each client's mean gradient and narrows the spread, at twice the simulated data. It does not reach the target.

**Public pre-training** is the standard remedy in the DP literature. The global model is first trained by non-private FedAvg on synthetic population 0, which is generated without any private data. It is then fine-tuned with DP at epsilon 1 on the private population 42. This reaches 15.07 % with fairness 0.971 and zero violations. All four Phase-3 and Phase-2 targets hold in the mean, on two of three seeds (14.94, 15.00, 15.26 %).

**The control is the important row.** The public model evaluated on the private households without any fine-tuning reaches 15.25 %. Private fine-tuning at epsilon 1 does not improve on it (difference -0.18 points, p = 0.20), and at epsilon 0.5 the noise costs 0.8 points. On this problem the curtailment policy transfers between household populations, so the private data contribute nothing measurable to peak reduction.

**Real households.** Public and private populations above come from the same generator, which favours transfer. The test was repeated with the Low Carbon London households as the private population (Table 6.3).

Table 6.3. Private population: 5,402 London households, three seeds.

| Setting | epsilon per household-day | Peak reduction | Jain | Violating hours |
|---|---|---|---|---|
| FedAvg on the London households | none | 10.69 ± 0.63 % | 0.977 | 0.000 |
| FedAvg + DP from scratch | 1 | 9.83 ± 1.60 % | 0.969 | 0.000 |
| Public pre-training only | 0 | 11.10 ± 0.19 % | 0.984 | 0.000 |
| Public pre-training, then private fine-tuning | 1 | 11.07 ± 0.99 % | 0.987 | 0.000 |
| Rule-based + mask | n/a | 10.34 % | 0.995 | 0.000 |
| Rule-based | n/a | 11.15 % | 1.000 | 0.229 |

The picture is the same on real data. The synthetic public model reaches 11.10 % on London households it has never seen, 0.40 points above federated training on those households themselves (p = 0.10). Fine-tuning at epsilon 1 changes nothing (difference -0.03 points, p = 0.92). DP from scratch loses 0.87 points against non-private FedAvg. The 15 % target is not reached on London households by any controller, as in Chapter 5: real evening demand is a plateau.

**Reading.** Two statements follow, and the thesis should make both.

1. The privacy target is met together with the other targets: epsilon 1 per household-day, 15.07 % peak reduction, fairness 0.971, zero violations, with public pre-training.
2. The stronger privacy result is that no private training data are needed. A policy trained on public synthetic households, deployed with the local comfort mask, matches every privately trained variant on both private populations. Federated fine-tuning with DP remains the mechanism to use if a later population turns out not to transfer; the experiments here did not find one.

## 6.7 Attacks (m7-t9, m7-t10)

Three attacks by the aggregator are run on the same client data under each mechanism (`experiments/privacy_attacks.py`, three trained global models, four rounds each). Table 6.4 gives the trained-model results.

| Mechanism | Membership AUC, worst case | DP bound on that AUC | Membership AUC, no side information | Re-identification, id column | Re-identification, behaviour only | Group inference, group column |
|---|---|---|---|---|---|---|
| FedAvg, no noise | n/a | n/a | 0.54 | 100 % | 82 % | 100 % |
| One gradient step, no clipping | 1.00 | 1.00 | 0.53 | 100 % | 44 % | 100 % |
| Clipping only | 1.00 | 1.00 | 0.53 | 100 % | 48 % | 100 % |
| epsilon 8 | 0.74 | 0.87 | 0.53 | 29 % | 32 % | 59 % |
| epsilon 3 | 0.61 | 0.68 | 0.53 | 12 % | 13 % | 39 % |
| epsilon 1 | 0.54 | 0.57 | 0.53 | 10 % | 8 % | 38 % |
| epsilon 0.5 | 0.52 | 0.54 | 0.52 | 9 % | 7 % | 36 % |
| Chance | 0.50 | | 0.50 | 7.1 % | 7.1 % | 35.7 % |

**Membership inference.** The worst-case adversary knows every other household-day of the batch. Without noise it identifies a member with certainty. Its measured AUC falls to 0.54 at epsilon 1 and stays under the theoretical bound of the Gaussian mechanism at every noise level, which is the empirical check that the implementation delivers the guarantee it claims. An attacker without that side information reaches only 0.53 to 0.54 even without any protection, because a batch of 128 household-days already hides one of them.

**Re-identification.** The shared network has one input per client identity, and only the owner writes to the weights of its own input. An unprotected update therefore names its sender with certainty, and names its income group through the group inputs in the same way. Removing those columns still leaves 82 % linkage across rounds for non-private FedAvg. At epsilon 1 all variants are at chance.

**Attribute inference.** The income group is recovered from 100 % of unprotected updates and from 38 % at epsilon 1, against a majority-class rate of 36 %.

**Occupancy.** The simulator has no occupancy variable, so the occupancy attack named in the plan cannot be run. Membership of a household-day and the income group are the sensitive facts that exist in this environment.

**Leakage reduction.** From no protection to epsilon 1: worst-case membership advantage from 0.50 to 0.04, re-identification from 100 % to chance, group inference from 100 % to chance.

## 6.8 Verdict against the Phase-3 privacy target

- **Formal target met.** Every household-day is protected at epsilon 1.0 with delta 1e-5, the accountant agrees with an independent implementation, and measured attacks stay inside the bound.
- **Utility at that budget.** Trained from scratch, the private policy reaches 13.36 % against the 15 % target. With public pre-training it reaches 15.07 % and all targets are met in the mean, on two of three seeds. Fairness and safety targets are met in every setting.
- **What the private data add.** Nothing measurable: the public model alone reaches 15.25 % on the reference population and 11.10 % on London households, level with the privately fine-tuned models.
- **Cumulative budget.** A household that takes part in all 195 rounds accumulates epsilon 21 at the per-day setting of 1.0. A deployment that needs a lifetime guarantee must use fewer rounds, subsample clients, or accept a weaker per-household statement.

## 6.9 Limitations

1. Federation is simulated in one process. Communication cost, stragglers and client dropout are not modelled.
2. No secure aggregation. With it, the noise could be added once to the aggregate and would be about 3.7 times smaller for the same guarantee against the aggregator.
3. The published aggregates and the shared reward terms are outside the guarantee.
4. Three seeds per configuration. The epsilon 1 and 0.5 means are not separated. The remedies of Section 6.6 were compared on the protocol days, so the choice among them is not an independent test.
5. A client is a cluster of 2,000 homes behind one profile.
6. Delta is fixed at 1e-5. The household-day guarantee does not extend to a household's whole history.
7. The transfer result rests on one synthetic generator and one real data set. A population with different appliances or tariffs may not transfer.

## 6.10 Figures and tables

Figure 6.1 `month7_privacy_utility.png`; Figure 6.2 `month7_training_curves.png`; Figure 6.3 `month7_attacks.png`. Tables 6.1 to 6.3 `month7_benchmark.csv`; Table 6.4 `month7_attacks_summary.csv`; statistics `month7_stats.csv`; target check `month7_targets.csv`.
