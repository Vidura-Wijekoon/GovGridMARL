# Changelog

All notable changes to this project are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); versioning is SemVer.

## [Unreleased] - 2026-12-09 (data and stack revision after the examiner-style review; not committed)
### Added
- `scripts/build_lcl_daily.py` -> `data/processed/lcl_daily.npz`: every London household on every
  day (5,566 x 485 x 48), tariff arm, income group, 2013 price signal.
- `scripts/build_ausgrid_dataset.py` -> `ausgrid_daily.npz`: 300 Australian homes with general use,
  switched hot-water circuit and solar. `scripts/analyse_real_flexibility.py` -> `real_flexibility.json`.
- Loaders `load_lcl_daily`, `load_ausgrid`, `household_split`; fixed train / validation / test split by
  household and by day; the test split is locked (`feeder_benchmark.py` needs `--final`).
- Case `feeder33` (IEEE 33-bus feeder) in `ieee14.py` and `GridMARLEnv`; `residential_mw`, `slack_vm`,
  homes-per-agent vector, real-day replay; `configs/env/feeder33.yaml`, `configs/experiment/feeder_real.yaml`.
- `govgridmarl.baselines`: perfect-foresight optimum with a proven bound (`optimal_plan`), best fixed
  timetable (`fixed_schedule`), voltage sensitivities, plan replay.
- `evaluation.stats`: `iqm`, `bootstrap_ci`, `holm`, `zero_event_upper_bound`.
- Grid replay (10 Dec): `experiments/grid_replay.py` records sampled validation days half-hour by
  half-hour for every controller (bus voltages, load, each agent's curtailment level) to
  `results/grid_replay/`; `scripts/grid_replay_page.py` writes `results/grid_replay.html`, also served
  at `/grid` by the status page. Video of the evidence batch: `docs/video/GovGridMARL_evidence.mp4`.
- Experiments `feeder_benchmark.py`, `feeder_summary.py`, `optimal_bound.py`, `flex_scenarios.py`;
  `scripts/run_revision_feeder.sh`; `scripts/revision_dashboard.py` (local status page).
- `tests/test_revision.py` (10 tests); `docs/reports/data_and_stack_revision.md`;
  `docs/evaluation_protocol.md` section 8; fourth video `docs/video/GovGridMARL_revision.mp4`.
- 10 Dec: `GridMARLEnv(peak_form="runmax")`: reward equal to the fall of the daily peak, with an exact
  per-agent difference reward (tested); `experiments/timetable_gap.py`, `timetable_gap_figure.py`,
  `scripts/run_timetable_gap.sh`; `docs/reports/timetable_gap.md`. `feeder_benchmark.py --stride,
  --checkpoint`. `.gitignore`: `env/` anchored to the root (it was hiding `configs/env/`).
- 10 Dec, evidence batch: `scripts/run_december_plan.sh` (64 runs), `scripts/evaluate_december_plan.sh`,
  `docs/reports/december_evidence.md`; loaders take `day_kind` (weekend days) and `days_of` (day window of
  another split; the test window stays with the test homes); `feeder_summary.py` reports seed spread.
### Changed
- `experiments/train.py` releases the raw data archive after building the dataset (0.3 GB per run).
- `requirements.in`: LightSim2Grid marked optional; `openpyxl` added. `data/README.md` rewritten.
### Validated (feeder, 36 London validation days, homes never used for training, 3 seeds, 200k steps)
- Proven upper bound of the peak cut 14.9 %; best plan found 14.7 %; fixed timetable 12.4 %;
  MAPPO-Lagrangian 9.3 %, IPPO 9.1 %, MAPPO 9.1 % (all with the comfort shield); rule + shield 7.1 %.
- Low-voltage half-hours per day: no control 6.6, learners 1.5 to 1.8, timetable 0.9, voltage-first plan 0.3.
- Measured flexibility: London price response -5.4 % (low 4.7, middle 6.1, high 5.3); Australian
  hot-water circuit 24.8 % of energy (22 / 24 / 27 % by size). Behavioural scenario: ceiling 6.9 %.
- Original 14-bus setting against the optimum: 21.8 % possible (learners 15.5 %); London mean-day
  clusters 15.8 % possible (learners 11.5 %).
- Ausgrid transfer (22 validation days, London-trained policies, no retraining): learners 10.7 to
  11.1 % (62 % of the 17.7 % optimum), fixed timetable 8.5 %, rule + shield 8.8 %.
- 10 Dec, why the timetable won: on their own reward the December learners score 2.33, the timetable
  1.38. MAPPO + shield with the daily-peak reward: 11.9 % on London validation days (81 % of the
  optimum, 0.55 low-voltage half-hours per day) and 13.1 % on Ausgrid days; peak term only: 8.0 %;
  600k steps: 9.2 %; one network per agent: 9.1 % (old reward), 12.5 % (daily-peak reward, 12.2 % on
  Ausgrid); no discounting: 12.0 %.
- 10 Dec, ten seeds on four day sets (London validation / weekends / other winter / Ausgrid 66 days):
  IPPO 12.8 / 13.6 / 13.4 / 12.4 %, MAPPO shared 11.9 / 13.1 / 12.3 / 12.2 %, MAPPO per-agent
  12.4 / 13.2 / 13.0 / 11.7 %, constrained MAPPO 10.3 / 10.7 / 11.0 / 11.5 %, timetable 12.4 / 13.6 /
  13.0 / 7.4 %. Federated 10.6 %, federated + DP at eps 1 9.3 % (centralised 12.9 %). Explanation
  fidelity at 5 groups 74 to 78 %.
- 89 tests pass (10 Dec); feeder solver within 2.5e-9 p.u. of pandapower.

## [0.8.0-dev] - 2026-12-03 (Month 8, tasks 1-5 - explainability, done ahead of schedule)
### Added
- `govgridmarl.explainability.ShapExplainer`: exact grouped Shapley values of the actor over 15 named
  feature groups (32,768 coalitions, interventional background, comfort mask as context);
  `Explanation`, `fidelity_curve`, `sufficiency`, `deletion`, `describe` (m8-t1).
- `docs/design/explanation_targets.md`: decision unit, targets, feature groups, fidelity definition (m8-t2).
- `experiments/explain_policy.py`: sanity checks, fidelity, KernelSHAP and LIME comparison (m8-t3..t5);
  `docs/reports/explainability_results.md`; `tests/test_explainability.py` (6 tests);
  `docs/logs/month8_log.md`.
### Validated (300 decisions per policy, one seed)
- Fidelity at 5 of 15 groups: 94.3 % (governed controller), 95.3 % (federated + DP); target 90 % met.
  On decisions that differ from the default action: 87.1 % and 70.2 % (target missed on that subset).
- KernelSHAP (300 samples) within 2 points of the exact fidelity at 0.02 s per decision; LIME top-3
  overlap with the exact values 0.62 and 0.53.
- The governed controller uses the income group and household identity inputs directly (3.0 and 2.8
  points) and hardly uses the burden signals (0.7 and 0.2 points).

## [0.7.0] - 2026-12-03 (Month 7 - federated learning and differential privacy)
### Added
- `FedIPPOAgent` (`agents/fed.py`, registry key `ippo_fed`): FedAvg over per-household IPPO learners
  with household-only actor and critic inputs; optional record-level DP-SGD (per-household-day
  gradients via `torch.func`, clipping, Gaussian noise, SGD or Adam, step decay) (m7-t1, t4).
- `govgridmarl.privacy`: `fedavg`, `get_flat`, `apply_delta`; `GaussianRDPAccountant`,
  `epsilon_for`, `noise_for_epsilon` (cross-checked against Opacus) (m7-t2, t5, t6).
- Configs `agent/ippo_fed.yaml`, `experiment/federated.yaml`; `init_from` (weights-only warm start).
- `scripts/run_phase3_month7{,b,c,d}.sh`: main batch, step-decay and batch-size remedies, public
  pre-training, real London households. `experiments/evaluate_month7.py` (m7-t3, t7, t8, t11..t13).
- `experiments/privacy_attacks.py`: membership inference (three attackers, DP bound), re-identification
  across rounds, income-group inference (m7-t9, t10).
- `docs/thesis/06_privacy.md` (Chapter 6 draft), `docs/logs/month7_log.md`; `reproduce.sh` stages
  `month7`, `month8`; `tests/test_privacy.py` (8 tests).
### Changed
- Trainer passes the rollout shape to the agent (`rollout_shape`), needed to regroup household-days.
- Journey page and `test.html` record Months 6-7 and Month 8 tasks 1-5; Month-6 log closed.
### Validated (reference population 42, 20 protocol days, 3 seeds)
- Centralised IPPO + mask 15.97 +- 0.32 % peak cut; FedAvg 15.04 +- 0.54 % (cost of federation
  0.93 points, p = 0.006). Fairness 0.95-0.97 and zero violating hours for every configuration.
- FedAvg + DP per household-day: eps 8 14.94 %, eps 3 14.73 %, eps 1 13.36 +- 3.84 %, eps 0.5 13.90 %.
- At eps 1: step decay 12.40 %, decay with 256 household-days per round 14.19 %, public pre-training
  then DP 15.07 +- 0.41 % (all targets met in the mean, 2 of 3 seeds). The public model alone,
  without any private data, reaches 15.25 +- 0.16 %.
- London households as the private population: FedAvg 10.69 %, DP eps 1 from scratch 9.83 %, public
  model alone 11.10 %, public then DP eps 1 11.07 %. The policy transfers; private data add nothing
  measurable to peak reduction on either population.
- Attacks: worst-case membership AUC 1.00 without noise, 0.54 at eps 1 (bound 0.57); re-identification
  100 % without noise, at chance at eps 1; income group 100 % without noise, 38 % at eps 1 (chance 36 %).
### Known limitations
- Cumulative epsilon of a household over 195 rounds is 21 at eps 1 per household-day.
- No secure aggregation, client sampling or communication model; three seeds per setting.

## [0.6.0] - 2026-11-14 (Month 6, first half - consolidation, scale and real data)
### Added
- Built-in NumPy Newton-Raphson power-flow backend (`Ieee14PowerFlow(backend="numpy")`, automatic
  fallback): same admittance matrices as pandapower, agreement to 1e-7 pu incl. renewables and N-1.
- IEEE-118 case (m6-t1): `GridMARLEnv(case="ieee118")`, weakest-bus-first cluster placement,
  envelope-based ratings, `configs/env/ieee118.yaml`.
- Action masking: `GridMARLEnv.action_mask()` comfort shield from each household's own state;
  masked logits in `ppo_core`, masks in the trainer buffer; rule-based policy honours the mask.
- Real data (m6-t4): `scripts/build_lcl_dataset.py` (Low Carbon London, 5,402 households with ACORN
  groups), `govgridmarl.data.load_lcl`, `env.data.source=lcl`; UCI sub-meter shares.
- Population decoupled from the training seed (`env.data.population`), `comfort_scale` (m6-t5).
- `experiments/consolidate_month6.py`: nominal, heat-wave, communication-failure, N-1, transfer and
  threshold-sensitivity evaluation from saved run configs; run scripts `run_phase2_month6{,b,c}.sh`;
  `scripts/reproduce.sh` (m6-t7).
- `test.html` six-month evaluation demo (`scripts/build_test_page.py`): journey, scoreboard,
  load-flow slide, day replay, system map, evidence, roadmap. `CURRENT_STAGE.md`.
- Docs: `docs/reports/phase2_milestone_report.md` (m6-t2/t6/t8), `docs/logs/month6_log.md`,
  `docs/lit_notes/lit_refresh_2026-11.md` (m6-t10), `docs/logs/compute_environment_2026-11.md`.
### Changed
- Observations are built vectorised and cached (numerically identical); formatting via `ruff format`.
- Thesis build finds a per-user pandoc and writes `thesis.docx`.
### Validated (population 42, 20 protocol days)
- Joint Lagrangian agent, 5 seeds x 500k steps: 15.24 +- 0.07 % peak cut, Jain (relative) 0.969,
  0.000 violating hours - all three Phase-2 targets on 5/5 seeds. Unconstrained: 15.60 %, 0.296.
- MAPPO + comfort mask: 15.47 %, 0.000 violations (3/3 seeds).
- Phase-1 five-seed baselines (m3-t9): PPO 15.83, IPPO 15.80, MAPPO 15.60 % (rule-based 15.0 %).
- Five synthetic populations: joint agent passes on 4; real London households: 11.5 % peak cut,
  zero violations.
- Learned constraint does not transfer (0.203 violating hours on unseen households, 0.216 at a
  10 % tighter comfort limit); the mask stays at zero.
- IEEE-118, 60 agents, 100k steps: mask learner 15.3 % peak cut, zero violations, Jain 0.95
  (all three targets, one seed); joint Lagrangian 13.0 %.
### Fixed
- IEEE-118 always uses the NumPy solver: LightSim2Grid's pandapower import differs from pandapower
  on case118 (0.014 pu in voltage, up to 0.28 in branch loading), which produced spurious thermal
  violations in a first evaluation.

## [0.5.0] - 2026-10-20 (Month 5 - safe RL & constraint satisfaction)
### Added
- Safety constraints (m5-t1/t2): `safety/constraints.py` (voltage band, thermal loading,
  comfort, no-blackout proxy, fairness constraint; `ConstraintSet`), `docs/design/safety_constraints.md`;
  env exposes `info["cost_vec"]` (magnitudes) and `info["cost_ind"]` (violating-step indicators),
  per-constraint violation counts, `fairness_target(_basis)`, N-1 line outages
  (`GridMARLEnv(contingency=k)`, `Ieee14PowerFlow.set_contingency`).
- Constrained learners (m5-t3/t4/t6): `agents/lagrangian.py` - `LagrangianController`
  (dual ascent / PID), `MAPPOLagrangianAgent`, `PPOLagrangianAgent`; cost critics and
  hooks in `ppo_core.py`; cost GAE, episode-cost tracking and multiplier logging in the
  trainer; configs `mappo_lagrangian`, `ppo_lagrangian`, experiment `fairness_safety`.
- Evaluation (m5-t9/t11/t12/t13): `experiments/evaluate_phase2.py` - ablation, joint
  target check, stress set, N-1 screening and tests, transfer-population scenario,
  stochastic-policy columns, multiplier figures; `scripts/safety_feasibility.py`;
  run scripts `run_phase2_month5.sh`, `run_phase2_month5b.sh`; 10 new tests (55 total).
- Docs: `docs/reports/safety_results.md`, `docs/thesis/safety_section.md` (m5-t14),
  `docs/logs/month5_log.md` with the meeting #4 agenda (m5-t15).
### Changed
- Lagrangian agents use the **indicator cost signal** by default (`cost_signal: indicator`):
  magnitude episode costs are O(0.03) on IEEE-14 and leave dual ascent inert (m5-t5).
- **Evaluation protocol section 7 (population rule):** policies are evaluated on the
  population they were trained on (dataset seed = training seed); population 42 is a
  transfer scenario. `pareto.py` / `evaluate_phase2.py` follow the rule; the Phase-1
  `evaluate.py` numbers (15.5 %) are population-42 numbers - regenerated in m6-t6.
- Version 0.5.0.
### Validated (3 populations x 120k steps, 20 protocol days each)
- All indicator-cost constrained learners: 0.000 violating hours (deterministic and
  stochastic) vs 0.250 unconstrained (p < 1e-4), peak reduction unchanged (14.6 vs 14.7 %,
  p >= 0.89), Jain relative 0.94-0.95. Joint agent: fairness and safety targets met on every
  population, peak >= 15 % on 2 of 3 (13.0 / 15.4 / 15.3 %; the shortfall on population 0 is
  shared by every learner incl. the Phase-1 baseline).
- Multiplier sweep: no oscillation at any rate; eta = 1.0 overshoots (lambda 15.6, -1.9 pp peak).
- N-1 / peak-demand stress: thermal overloads identical for every policy (unrelievable by
  DR, planning case); comfort violations 0.23-0.28 -> 0.00-0.09 at equal peak reduction.
- Transfer to unseen households: 0.21 violating hours (vs 0.30) - constraints are learned
  per population; motivates the Month-9 runtime guardrail.

## [0.4.0] - 2026-10-20 (Month 4 - multi-objective & fairness formulation)
### Added
- Fairness metrics (m4-t1): `fairness/metrics.py` - Jain on kWh and on relative burden
  B_i/F_i, Gini, income-group gap ratio, vulnerable/other burden ratio, `fairness_report`;
  vulnerability tags (m4-t2) in the synthetic generator and the UK-DALE/REDD loaders.
- Fairness reward (m4-t3): `GridMARLEnv(fairness_form=jain|gap, fairness_basis=kwh|fraction)`,
  per-step term F/T, unweighted objective vector `info["objectives"]`, new episode KPIs
  (`jain_frac`, `gini_kwh`, `group_gap_ratio`, `vulnerable_burden_ratio`), trainer logs.
- Scalarisation (m4-t4): `agents/scalarization.py` (WeightedSum, Chebyshev, LAMBDA_GRID);
  MOPPO (m4-t8): `agents/moppo.py` preference-conditioned multi-objective MAPPO with a
  vector critic; trainer multi-objective rollout path; `compute_gae` over trailing dims.
- Pareto tooling (m4-t5/t9): `evaluation/pareto.py` (non-dominated set, 2-D hypervolume,
  C-metric), `evaluation/targets.py` (`check_targets`), `experiments/pareto.py`
  (sweep tables, significance, operating point, figures), `scripts/run_phase2_month4.sh`,
  `scripts/fairness_feasibility.py`, Hydra experiments `fairness_sweep`, `moppo_ieee14`.
- Docs: `docs/design/acceptance_thresholds.md` (m4-t10), `docs/reports/fairness_tradeoff.md`
  (m4-t7/t12), `docs/thesis/fairness_section.md` (m4-t14), `docs/logs/month4_log.md` (m4-t15);
  thesis build pipeline `docs/thesis/thesis.yaml` + `scripts/build_thesis.py`, `make thesis`
  (closes m1-t12); evaluation protocol section 6; CI smoke for MOPPO and the constrained agent.
### Changed
- **Evaluation protocol amendment (rule 5 of the thresholds note):** the Phase-2 Jain gate
  (>= 0.85) is evaluated on relative burden B_i/F_i instead of kWh burden. Reason: the
  kWh region is empty for every policy on this population (flexible energy spans 0.81-5.91
  kWh/home/day, ratio 7.3): scripted equal-fraction/equal-kWh blends reach at most 9.0 %
  peak reduction at Jain_kWh >= 0.85, and 15 % requires every home at the 60 % cap
  (Jain_kWh 0.735, 25 % comfort violations). Jain_kWh, Gini, group gap and vulnerable ratio
  stay in every table. Evidence: `results/tables/fairness_feasibility.csv`.
- `configs/reward/fairness.yaml` fairness weight 2.0; `make phase2-m4 pareto` targets.
### Validated (3 populations x 120k steps, 20 held-out days; own-population numbers after the
### protocol clarification of 0.5.0 - the population-42 numbers first reported on 2026-10-20
### were 15.6-15.7 % peak / Jain_kWh 0.648-0.694)
- Weighted-sum sweep lambda in {0 .. 8}: peak reduction flat at 14.7 % (every lambda; population 0
  gives 13 % for every learner), Jain_kWh 0.589 -> 0.652, Jain_frac 0.949 -> 0.980, violation
  rate 0.23 -> 0.29, income-group gap 9.4 -> 7.3, vulnerable/other burden 0.15 -> 0.18
  (kWh-equality asks the vulnerable for more). Rule-based DR on the same populations: 11.2 %.
- MOPPO: one model reproduces the six-model front (hypervolume 6.97 vs 7.09) but is
  insensitive to its preference input (recorded limitation).
- Gap/fraction form: best peak reduction (14.8 %) and lowest violation rate (0.22).
- Month-4 gate on the amended basis: Jain met at every lambda; peak >= 15 % met on populations
  1-2 only (the population-0 shortfall is a Phase-1 baseline property); lambda = 2 carried to
  Month 5 as shaping.

## [0.3.2] - 2026-09-07
### Changed
- Phase-1 dashboard regenerated around the supervisor's narrative: section nav; (1) grid &
  power flow — one-line diagram beside the Newton-Raphson / load-balance panel; (2) bus
  selection & dimensions — sensitivity table, per-unit conversions, constraint formulae;
  (3) energy share — share sweep 0-80 % plus wind-fraction sweep 20/70/80/90 % at 80 % share,
  "grid as a whole" vs "energy-share view" KPIs and a cross-scenario sweep chart;
  (4) demand-response results incl. the 20-day protocol table; (5) gate verdict and
  publication plan.
- `scripts/showcase.py`: `ENERGY_SCENARIOS` carry a group tag; `_protocol_results()` reads
  `results/tables/benchmark.csv` + `compute_profile.json` for the gate pill.

## [0.3.1] - 2026-09-06
### Added
- Generation mix / energy share (supervisor request): `attach_renewables` (PV static
  generators at the 11 load buses, wind farm at B2), `Ieee14PowerFlow.solve(pv_mw, wind_mw)`,
  `GridMARLEnv(renewable_share, wind_fraction, wind_variability)` with per-step `info["mix"]`
  and episode KPIs (renewables consumed, surplus exported, net-import peak, system losses);
  `PFResult` now carries renewable/slack/per-generator MW and the NR iteration count.
- `scripts/grid_analysis.py` (PASS log + `results/tables/grid_analysis.json`): bus types & kV,
  Newton-Raphson iterations and P/Q balance, cluster MW scaling, rating derivation, +5 MW
  bus-sensitivity test, energy-share scenario table; `docs/design/grid_electrical_basis.md`.
- Dashboard panels: Power-flow analysis (per hour), Why the clusters sit on these buses,
  Energy share scenarios (0–80 %, wind/PV splits) with stacked generation-mix chart and
  "grid as a whole" vs "energy-share view" KPIs, Dimensions and calculations.
- `experiments/evaluate.py --energy-share`: sweep for all trained seeds ->
  `energy_share_{sweep,summary}.csv`, `figures/energy_share_sweep.png`.
- Methods draft §3.2.6–3.2.7; milestone report §4b; 3 new env tests (37 total).
### Validated
- Backends agree with renewables (1e-15 pu); energy balance closes per step; renewables
  displace slack generation monotonically; PV-heavy 80 % share -> 1,800 MWh surplus and
  max loading 1.32 (constraint case for Phase 2). Phase-1 policies are invariant to the mix.

## [0.3.0] - 2026-09-06
### Added
- Phase-1 baseline learners (m3-t1..t3): `agents/ppo_core.py` — one clipped-PPO/GAE
  core parameterised by actor/critic inputs — with `PPOAgent` (centralised
  controller), `IPPOAgent` (independent) and `MAPPOAgent` (CTDE, the thesis learner);
  `agents/heuristic.py` rule-based DR and no-control benchmarks; `make_agent` registry.
- Trainer (m3-t5/t6): `training/trainer.py` — lock-step vector envs, GAE, PPO updates,
  deterministic evaluation on held-out seeds, `metrics.csv`/`eval.csv`/`summary.json`,
  checkpoints, MLflow logging, and the written convergence test (`convergence_test`).
- Hydra wiring (m3-t4): `experiments/train.py` builds env/agent/trainer from `configs/`;
  `run_root`/`run_tag`; `experiment/baseline_cloud.yaml`; sweep spec in `experiments/sweeps/`.
- Evaluation (m3-t7/t8/t10): `docs/evaluation_protocol.md`; `experiments/evaluate.py`
  produces `results/tables/{benchmark,per_seed,per_seed_stress,significance}.csv`,
  `compute_profile.json` and `results/figures/{training_curves,benchmark,daily_profile,
  burden_by_group}.png`, and prints the Phase-1 gate verdict.
- Cloud trend runs (m3-t5/t9): 3 learners x 3 seeds x 120k steps under `results/runs/`;
  laptop script `scripts/run_baselines.ps1` (5 seeds x 500k) and `run_baselines_cloud.sh`.
- Docs: `docs/thesis/methods_draft.md` (m3-t12), `docs/reports/phase1_milestone_report.md`
  (m3-t14/t15), `docs/logs/month1_log.md` (m1-t15).
- Tests (m3-t13): `tests/test_agents.py` (act/update/checkpoint round-trip, GAE, heuristics);
  CI installs the CPU stack, runs ruff, pytest, `validate_env.py` and a 2-update training smoke.
- Showcase: `scripts/showcase.py` + `Start_Show.bat` regenerate and open the interactive
  IEEE-14 status page (`docs/status/govgridmarl_status.html`).
### Changed
- `GridMARLEnv` reward: shared terms in difference form relative to the no-control load
  (do-nothing = 0) and per-agent *difference rewards* by default (`reward_mode`);
  pilot runs with a plain team reward collapsed to "never curtail" (see Methods 3.2.4).
- Convergence tolerance 2 % -> 5 % (day-to-day demand noise alone gives ~3 %).
- Ruff config ignores E501/E731/B019/B023 (black owns line length); code black-formatted.
### Validated
- Phase-1 gate PASS: MAPPO 15.5 +- 0.3 % peak reduction on 20 held-out days vs 15.0 %
  rule-based DR; Jain 0.66, violation rate 0.29 (the Phase-2 gap); 6/9 seeds meet the
  convergence rule; ~550 env-steps/s per core including learning.

## [0.2.0] - 2026-09-06
### Added
- Design docs (m2-t5..t8): `docs/design/{governance_gap,cmomg_formulation,
  agents_and_spaces,reward_and_constraints}.md`.
- Data (m2-t9/t10): `data/synthetic.py` calibrated household generator (income groups,
  TDCV/UK-DALE anchors), `data/loaders.py` for UK-DALE/REDD with the same `LoadDataset`,
  `docs/data/datasets.md` (access, licences, calibration table).
- IEEE-14 mapping and fast power flow (m2-t11): `household_bus_map`, `attach_households`,
  `set_thermal_limits` (1.5 x nominal; case14 ships without ratings), `Ieee14PowerFlow`
  on LightSim2Grid (~0.1 ms/solve) with pandapower fallback.
- Environment (m2-t12/t13): `GridMARLEnv` PettingZoo `ParallelEnv` — 14 cluster agents,
  17-dim observations, `Discrete(5)` curtailment with rebound, peak/cost/comfort reward,
  measured voltage/thermal/comfort constraint costs, `state()` for centralised critics,
  `episode_summary()` KPIs; `make_env` factory; `configs/env/ieee14.yaml` filled in.
- Validation (m2-t14): `scripts/validate_env.py` (14 checks, PASS log) and
  `tests/test_env.py` (13 tests incl. PettingZoo API and backend agreement).
### Fixed
- Transformer ratings are kept outside `net.trafo.sn_mva` (pandapower defines
  `vk_percent` relative to it — writing ratings there changed the impedance).
- Upper voltage limit 1.10 pu (case14 generator set-points hold bus 8 at 1.09 pu).

## [0.1.3] - 2026-07-30
### Added
- IEEE-14 Newton-Raphson power flow (task m1-t14): `scripts/solve_ieee14_powerflow.py`
  loads pandapower `case14`, solves with NR, prints per-bus voltages and branch
  loadings, and asserts voltages in [0.94, 1.10] pu, no branch overload, active
  AND reactive power balance closing to <1e-3, plus a determinism re-solve check.
- Deliverable log: `results/logs/ieee14_powerflow_20260730_004228.log` (PASS).
- `envs/govgrid_envs/ieee14.py`: `load_ieee14`, `run_power_flow`, and a new
  `power_balance` helper (previously all `NotImplementedError` stubs).
### Fixed
- Reactive power balance now includes the case14 shunt capacitor (-21.18 Mvar);
  without it the balance appeared off by ~21 Mvar. Voltage band widened to 1.10
  pu because generator setpoints legitimately reach 1.09 pu (bus 8).
### Validated
- NR converges in ~50 ms on CPU (no numba); slack+gen 272.4 MW = load 259.0 MW
  + losses 13.4 MW; reactive mismatch 1.6e-08 Mvar.

## [0.1.2] - 2026-07-29
### Added
- Grid2Op / L2RPN sandbox smoke test (task m1-t13): `scripts/smoke_grid2op.py`
  verifies the install end-to-end — env creation (LightSim2Grid backend),
  IEEE-14 structure checks, seeded reset, full DoNothing episode, topology +
  redispatch action round-trip, Runner replay, and seeded reproducibility
  (requires `env.set_id()` — chronics rotate on reset independently of seed).
- Deliverable log: `results/logs/grid2op_smoke_20260729_124637.log` (PASS).
### Changed
- `envs/govgrid_envs/grid2op_sandbox.py`: `make_sandbox` implemented (was a
  stub) — prefers LightSim2Grid backend, falls back to PandaPower.
### Validated
- `l2rpn_case14_sandbox` full dataset (1,004 chronics) runs at ~1,000 env
  steps/s on CPU with lightsim2grid 0.13.1 under grid2op 1.12.4.

## [0.1.1] - 2026-06-10
### Added
- Reproducible Python environment (task m1-t2): `requirements.in` (direct deps),
  `requirements.lock` (179-package pinned transitive closure for Python 3.11 /
  Linux, resolved with `uv pip compile`), and a pinned `environment.yml`.
- Core stack pinned: torch 2.12.0, pettingzoo 1.26.1, supersuit 3.11.0,
  gymnasium 1.3.0, grid2op 1.12.4, pandapower 3.4.0, lightsim2grid 0.13.1,
  shap 0.49.1, opacus 1.6.0, hydra-core 1.3.2, wandb 0.27.2, mlflow 3.13.0,
  numpy 2.3.5, numba 0.65.1.
### Changed
- `scripts/setup_env.sh` now installs from the lock (conda / uv / pip).
- `requirements.txt` repurposed as a pointer to `requirements.lock`.
### Validated
- IEEE-14 Newton-Raphson power flow converges; numba 0.65.1 JIT works under numpy 2.3.5.

## [0.1.0] - 2026-06-09
### Added
- Initial version-controlled repository skeleton (roadmap task m1-t1).
- Package layout: `src/govgridmarl` (agents, fairness, safety, privacy,
  explainability, governance, data, training, evaluation, utils) and
  top-level `envs/govgrid_envs`.
- Working reference implementations: Jain fairness index, evaluation metrics,
  reproducible seeding, hash-chained audit log.
- Hydra config tree, experiment entrypoints, pytest suite, CI workflow,
  MIT license, CITATION.cff, and documentation (architecture, roadmap).
