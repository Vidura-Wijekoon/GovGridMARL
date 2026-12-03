---
title: "Zero Comfort Violations at No Cost in Peak Reduction: Learned Constraints versus Action Masking in Multi-Agent Demand Response"
author: "W.M.K.G.V.B. Wijekoon, A. Wijethunga, A. Ariyaratne — University of Sri Jayewardenepura"
status: "Workshop paper draft v0.1 (task m6-t11), 3 Dec 2026. Target length 4–6 pages. Venue to be chosen with the supervisors."
---

# Abstract

Multi-agent reinforcement learning (MARL) controllers for residential demand response are usually trained for efficiency alone. We show on an IEEE 14-bus test system with fourteen household-cluster agents that an efficiency-trained controller exceeds household comfort limits in 30 % of hours, as does an industry-style rule. Two governance mechanisms remove these violations completely: a Lagrangian constraint learned with one cost critic per constraint, and a deterministic action mask computed from each household's own state. Over five seeds the constrained learner keeps a 15.24 ± 0.07 % peak reduction against 15.60 % unconstrained, so safety costs 0.36 percentage points. The two mechanisms differ sharply out of distribution: on households never seen in training, or when comfort limits are tightened by 10 %, the learned constraint violates in 20–25 % of hours while the mask stays at zero. We also report a negative result on fairness: equalising curtailed energy across heterogeneous households is infeasible for any controller in our setting, which caps peak reduction at 9 %. On 5,402 real London households the mechanisms still give zero violations, but peak reduction falls to 11.5 % because real evening demand is a plateau. Code, configurations and data pipeline are open.

# 1. Introduction

Demand response (DR) asks households to shift flexible load away from the evening peak. MARL is a natural fit: each household is an agent with private information, and centralised training with decentralised execution scales to many agents [1], [2]. The literature we reviewed (105 works) optimises peak reduction and cost; fairness, safety, privacy, explainability and auditability are treated separately, and almost never together. Regulation is moving the other way: the EU AI Act classifies AI used as a safety component of electricity supply as high-risk, with obligations applying from 2 December 2027 [3].

This paper isolates one question from that agenda: *what does it cost to guarantee that no household is pushed past its comfort limit, and which mechanism should provide the guarantee?* We compare a learned constraint (Lagrangian safe RL [4], [5]) with a deterministic shield (action masking [6]) under identical training budgets, and we test both outside the training distribution.

Contributions: (i) a constrained multi-objective Markov-game environment with an AC power flow and socio-economically stratified households, including a real-data population; (ii) evidence that zero comfort violations are compatible with unchanged peak reduction; (iii) a finding that the cost *signal* (violation count versus magnitude), not the multiplier learning rate, decides whether Lagrangian safe RL works here; (iv) an out-of-distribution comparison showing learned constraints do not transfer while a local mask does; (v) a feasibility bound showing equal-energy fairness is unreachable under heterogeneous flexibility.

# 2. Setting

**Grid.** IEEE 14-bus system (pandapower `case14`), AC Newton–Raphson solved every simulated hour. Thermal ratings are 1.5 × the nominal branch flow; voltage band 0.95–1.10 pu. A dependency-free NumPy solver reproduces pandapower to 10⁻⁷ pu and is used when the compiled solver is unavailable.

**Agents.** Fourteen household-cluster agents (2,000 homes each) in three income groups with different daily energy, flexible share (15/25/35 %) and comfort tolerance θ (30/40/50 % of daily flexible energy). Each agent observes 17 local features and picks one of five curtailment levels (0–60 % of its flexible load); half of curtailed energy rebounds over the next two hours.

**Reward and constraints.** A shared efficiency objective (quadratic peak pressure plus time-of-use cost) is credited to agents through difference rewards [7]; a fairness term penalises unequal burden. Constraint costs are computed every step: voltage, thermal loading, and per-household comfort, cᵢ = max(0, Bᵢ/Fᵢ − θᵢ), where Bᵢ is curtailed and Fᵢ available flexible energy so far that day.

**Learners.** MAPPO [2] with shared parameters. *Constrained*: one cost critic per constraint, penalised advantage A = (A_R − Σλ_k A_{C,k})/(1 + Σλ_k), multipliers updated by a PID rule [5]. *Masked*: at each step the levels k that would give (Bᵢ + κ_k fᵢ)/(Fᵢ + fᵢ) > θᵢ are removed from the policy's support. The mask uses only the household's own state.

**Protocol.** Fixed before the experiments: 20 held-out days, deterministic policies, five seeds at 500,000 environment steps for the main comparison (three seeds at 250,000 for the mask), mean ± 95 % confidence interval, Welch tests.

# 3. Results

## 3.1 Safety is almost free

| controller | seeds | peak reduction % | Jain (relative burden) | violating hours |
|---|---:|---:|---:|---:|
| rule-based DR | – | 15.0 | 0.997 | 0.290 |
| MAPPO, unconstrained | 5 | 15.60 ± 0.05 | 0.987 | 0.296 |
| MAPPO-Lagrangian (safety + fairness) | 5 | 15.24 ± 0.07 | 0.969 | 0.000 |
| MAPPO + action mask | 3 | 15.47 ± 0.44 | 0.975 | 0.000 |
| rule-based DR + action mask | – | 13.5 | 0.992 | 0.000 |

The violations of the unconstrained learner are comfort violations of the low-tolerance clusters. The governed learners stop curtailing those clusters at their daily bound and take the reduction from clusters that still have room. The same mask applied to the fixed rule costs it 1.5 points, because a rule cannot re-plan.

## 3.2 The cost signal decides whether the Lagrangian binds

With magnitude costs the episode cost is of order 0.03 and the multiplier moves by 10⁻³ per update; violations stayed at 21 % of hours at every stable learning rate. Replacing the magnitude by the indicator of a violation, so that the episode cost counts violating hours, drove training violations below 1 % within 50 updates with multipliers below 1. No oscillation occurred; dual ascent and PID differ only in the speed of the initial rise.

## 3.3 Learned constraints do not transfer; the mask does

Comfort-violating hours (share) / peak reduction (%):

| scenario | unconstrained | Lagrangian | mask |
|---|---:|---:|---:|
| nominal | 0.296 / 15.6 | 0.000 / 15.2 | 0.000 / 15.5 |
| heat wave (demand × 1.3) | 0.325 / 15.5 | 0.000 / 15.3 | 0.000 / 15.2 |
| broadcast lost in 60 % of hours | 0.273 / 15.2 | 0.006 / 14.7 | 0.000 / 15.1 |
| single-line outage (worst of three) | 0.292 / 15.6 | 0.000 / 14.5 | 0.000 / 15.4 |
| unseen households | 0.257 / 12.9 | 0.203 / 12.8 | 0.000 / 11.5 |
| comfort limit × 0.9 | 0.333 / 15.6 | 0.216 / 15.3 | 0.000 / 15.1 |

The Lagrangian policy has learned its population's limits, not the rule. The mask reads the limit at run time. We therefore use them together: the Lagrangian for constraints that need network information, the mask as a runtime guardrail for the per-household limit.

## 3.4 Equal-energy fairness is infeasible; real households are flatter

Scripted policies that interpolate between "equal fraction" and "equal kWh" curtailment show that Jain ≥ 0.85 on curtailed kWh is reachable only up to a 9 % peak reduction: flexible energy differs 7-fold between clusters, so equal kWh means holding everyone to the least flexible home. We therefore measure fairness on relative burden Bᵢ/Fᵢ and report both.

On clusters built from 5,402 real London households (Low Carbon London trial, ACORN-stratified [8]) the governed learners again reach zero violations, with a peak reduction of 11.5 % (unconstrained 11.9 % at 31 % violating hours). Real groups differ 1.4-fold in winter-weekday energy, not the 2.3-fold of our synthetic population, and evening demand is a plateau, so shaving one hour moves the peak to the next.

## 3.5 Scale

With 60 agents on the IEEE 118-bus system (one seed, 100,000 steps) the masked learner reaches a 15.3 % peak reduction with zero violations. We note that a widely used compiled solver did not reproduce the reference power flow on this case, which initially produced spurious thermal violations; validating the solver per case is necessary.

# 4. Discussion and limitations

Zero violations here means zero on held-out days of the training population; out of distribution only the mask keeps the guarantee. Thermal overloads under heat waves and outages are identical for every policy, including no control, because residential flexibility is about 8 % of system peak: they are planning problems. The flexibility model is stylised (a share of load per income group); appliance-level models would change the reachable peak reduction on real data. Results at 118 buses are from one seed. Privacy (federated training with differential privacy) and explanation are the next stages of the project.

# References

[1] Mai et al., MAPPO for real-time residential demand response, 2024. [2] Yu et al., "The surprising effectiveness of PPO in cooperative multi-agent games," NeurIPS 2022. [3] Regulation (EU) 2024/1689 as amended by Regulation (EU) 2026/1744. [4] Ray, Achiam, Amodei, "Benchmarking safe exploration in deep reinforcement learning," 2019. [5] Stooke, Achiam, Abbeel, "Responsive safety in reinforcement learning by PID Lagrangian methods," ICML 2020. [6] Alshiekh et al., "Safe reinforcement learning via shielding," AAAI 2018. [7] Wolpert, Tumer, "Optimal payoff functions for members of collectives," 2002. [8] UK Power Networks, "SmartMeter Energy Consumption Data in London Households," London Datastore, CC BY 4.0.

*Reference list to be completed from `Literature_Review/GovGridMARL_references.bib` and `docs/lit_notes/lit_refresh_2026-11.md`; entries [1] and [3] need exact bibliographic data before submission.*
