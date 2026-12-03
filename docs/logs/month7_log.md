# Month-7 Log — Federated learning & privacy (written 3 Dec 2026)

**Period:** December 2026 · **Phase:** P3 Privacy, XAI & Audit · **Author:** Vidura

All Month 7 work was done in one session on 3 December 2026. The supervisor meeting has not been held.

## Deliverables

| # | Task | Status | Evidence |
|---|------|--------|----------|
| m7-t1 | Refactor to federated structure | Done | `agents/fed.py` (`FedIPPOAgent`, mode `ippo_fed`): local actor and critic per household, shared global model, mask for safety |
| m7-t2 | Implement FedAvg aggregation | Done | `privacy/fedavg.py` (`fedavg`, `get_flat`, `apply_delta`), tested |
| m7-t3 | Validate FedAvg vs centralised | Done | 15.04 ± 0.54 % against 15.97 ± 0.32 %, p = 0.006; fairness and safety unchanged |
| m7-t4 | Implement DP-SGD | Done | per-household-day gradients with `torch.func.vmap`, clipping, Gaussian noise; per-example gradients tested against autograd |
| m7-t5 | Add privacy accountant | Done | `privacy/dp.py` (`GaussianRDPAccountant`), equal to the Opacus accountant to 1e-6 |
| m7-t6 | Tune DP to epsilon ≤ 1.0 | Done | 12 pilots below; from scratch 13.4 %, with public pre-training 15.07 % |
| m7-t7 | Measure privacy-utility trade-off | Done | epsilon 8, 3, 1, 0.5 × 3 seeds; `results/figures/month7_privacy_utility.png` |
| m7-t8 | Benchmark FL variants | Done | `results/tables/month7_benchmark.csv`: centralised, FedAvg, FedAvg + DP, remedies, rule-based |
| m7-t9 | Run membership/occupancy attack | Done for membership, linkage and group inference | `experiments/privacy_attacks.py`; occupancy is not a variable of the simulator |
| m7-t10 | Quantify leakage reduction | Done | `results/tables/month7_attacks_summary.csv`, `month7_attacks.png` |
| m7-t11 | Confirm performance retained | Fairness and safety retained everywhere; peak target retained at epsilon 1 only with public pre-training (2 of 3 seeds) | `results/tables/month7_targets.csv` |
| m7-t12 | Statistical analysis of privacy | Done | Welch test and Cliff's delta, `results/tables/month7_stats.csv` |
| m7-t13 | Generate privacy figures | Done | `month7_privacy_utility.png`, `month7_training_curves.png`, `month7_attacks.png` |
| m7-t14 | Draft Privacy section | Done | `docs/thesis/06_privacy.md` (Chapter 6) |
| m7-t15 | Supervisor meeting #5 | Open | agenda below |

## Pilots at epsilon 1 (m7-t6)

One seed each, one DP-SGD step per round, clip norm 5 unless stated. Final evaluation peak reduction.
The untrained masked policy sits at about 10 %.

| Pilot | Household-days per client and round | Hidden units | SGD step | Steps | Peak cut |
|---|---|---|---|---|---|
| A | 32 | 128 | 0.01 | 150k | 10.4 % |
| B | 32 | 32 | 0.01 | 150k | 10.0 % |
| F | 32 | 32 | 0.03 | 150k | 10.5 % |
| C | 128 | 32 | 0.01 | 600k | 10.6 % |
| D | 128 | 32 | 0.03 | 600k | 10.4 % |
| E | 128 | 64 | 0.03 | 600k | 10.7 % |
| G | 128 | 32 | 0.1 | 400k | 10.7 % |
| H | 128 | 32 | 0.3 | 400k | 13.8 % |
| I | 128 | 32 | 1.0 | 400k | 13.2 %, entropy collapsed to 0.16 |
| J | 32 | 32 | 0.3 | 150k | 12.6 % |
| K | 128 | 64 | 0.3 | 400k | **14.9 %** |
| L | 128 | 32 | 0.3, clip norm 2 | 400k | 10.7 % |

Setting K was adopted and run for 600k steps on three seeds.

## Main results (reference population 42, 20 protocol days, 3 seeds)

| Configuration | epsilon per household-day | Peak cut | Jain (relative) | Violating hours |
|---|---|---|---|---|
| Centralised IPPO + mask | none | 15.97 ± 0.32 % | 0.968 | 0.000 |
| FedAvg | none | 15.04 ± 0.54 % | 0.964 | 0.000 |
| FedAvg + DP | 8 | 14.94 ± 1.67 % | 0.953 | 0.000 |
| FedAvg + DP | 3 | 14.73 ± 1.02 % | 0.954 | 0.000 |
| FedAvg + DP | 1 | 13.36 ± 3.84 % | 0.964 | 0.000 |
| FedAvg + DP | 0.5 | 13.90 ± 2.20 % | 0.950 | 0.000 |

## Follow-up at epsilon 1 (same protocol, 3 seeds each)

| Setting | Peak cut | Seeds at 15 % or more |
|---|---|---|
| As first tuned | 13.36 ± 3.84 % | 0 of 3 |
| Step decay 0.99 per round | 12.40 ± 5.58 % | 0 of 3 |
| Step decay, 256 household-days per round | 14.19 ± 1.77 % | 0 of 3 |
| Public pre-training on synthetic population 0, then DP fine-tuning | **15.07 ± 0.41 %** | 2 of 3 |
| Public pre-training only, no private data | 15.25 ± 0.16 % | 3 of 3 |
| Public pre-training, then fine-tuning at epsilon 0.5 | 14.47 ± 1.87 % | 1 of 3 |

Private population = London households (Low Carbon London):

| Setting | Peak cut |
|---|---|
| FedAvg, no noise | 10.69 ± 0.63 % |
| FedAvg + DP at epsilon 1 from scratch | 9.83 ± 1.60 % |
| Public pre-training only | 11.10 ± 0.19 % |
| Public pre-training, then DP fine-tuning at epsilon 1 | 11.07 ± 0.99 % |

Finding: the policy transfers. The public model without private data is level with every privately
trained variant on both populations. Fine-tuning at epsilon 1 neither helps nor hurts.

## Decisions

1. **Federate IPPO, not MAPPO.** A critic on the global state would need every household's data.
2. **Privacy unit: household-day.** The per-day epsilon is the headline. The cumulative epsilon of a
   household over all rounds is logged next to it for every run.
3. **Safety by mask in the federated setting.** No cost critic is federated.
4. **Report the curve.** The thesis shows epsilon 8 to 0.5 with the utility at each, not one tuned point.
   The epsilon 0 control (public model, no private data) is part of every table.
5. **Occupancy attack replaced.** Membership of a household-day, re-identification across rounds and
   income-group inference are the attacks that the simulator supports.

## Known issues / open items

* Peak target at epsilon 1 is met only with public pre-training, and the public model alone does as well.
  The private data add nothing measurable on either population.
* The remedies were compared on the protocol days. The choice among them is not an independent test.
* Three seeds per setting; one slow seed dominates the epsilon 1 mean.
* The shared network takes the household id and the income group as inputs. Unprotected updates reveal both
  with certainty. A design without these inputs would leak less and is worth one ablation.
* No secure aggregation, no client sampling, no communication model.
* Meeting outcomes #3 and #4 are still blank.

## Supervisor meeting #5 (m7-t15)

Not held. Proposed agenda:

1. Is epsilon 1 per household-day the reading of the proposal's privacy target, given the cumulative
   budget over training?
2. The public model without private data matches every private variant. Should the thesis lead with
   "no private training data needed", and keep federated DP as the fallback mechanism?
3. Is the centralised reference with the mask the right comparator for "performance retained"?
4. Phase-2 gate sign-off, still open from November.

**Outcome:** _to be filled in after the meeting._
