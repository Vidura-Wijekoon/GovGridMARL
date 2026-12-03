# Internal code review and refactor (task m6-t9)

**Date:** 3 Dec 2026 · **Scope:** training pipeline (`training/trainer.py`, `agents/ppo_core.py`, `agents/lagrangian.py`), environment, evaluation scripts · **State reviewed:** v0.6.0 (64 tests, lint clean).

## Refactors done

| item | before | after |
|---|---|---|
| Power-flow back-ends | LightSim2Grid with a silent 70 ms pandapower fallback | three explicit back-ends; NumPy Newton–Raphson fallback validated against pandapower; IEEE-118 pinned to the validated solver |
| Observation builder | one Python call per agent, twice per step | vectorised and cached (numerically identical; 14- and 60-agent cases) |
| Case handling | IEEE-14 hard-coded | `load_case`, `load_bus_priority`, envelope ratings; `case` is a config key |
| Learner hooks | Lagrangian and MOPPO logic would have forked the PPO update | `_shape_advantage`, `_extra_loss`, `_post_update`, `extra_state` hooks in one PPO core |
| Statistics | `ci95` / Welch / Cliff's δ copied in four scripts | `govgridmarl.evaluation.stats` (unit-tested), used by the Month-6 and Phase-3 scripts |
| Population | dataset seed tied to the training seed | `env.data.population`; evaluators rebuild the environment from each run's saved config |

## Findings left open (tracked, not blocking)

1. **Trainer size.** `Trainer.collect` handles scalar, multi-objective, constrained and masked rollouts in one method (≈ 100 lines). It is covered by tests for each mode; splitting it into a buffer class is scheduled with the Phase-4 integration (m10-t3), when the federated path joins.
2. **Old evaluation scripts** (`experiments/evaluate.py`, `pareto.py`, `evaluate_phase2.py`) still carry their local statistics helpers and build environments themselves. They are frozen as the record of Months 3–5; new work uses `consolidate_month6.py` and the shared module.
3. **Convergence rule.** `convergence_test` flags constrained runs as not converged because multipliers drift slowly while KPIs are stable. A KPI-based rule (peak reduction and violation rate over the last 20 % of updates) should replace it before the final evaluation (m11-t3).
4. **Class name.** `Ieee14PowerFlow` now also serves IEEE-118; an alias `GridPowerFlow` is exported and the old name is kept for compatibility.
5. **Silent fallbacks.** The 14 Nov incident (a blocked native library degrading speed 20-fold without an error) shows that back-end selection must be logged. The trainer now logs the power-flow back-end at start-up.

## Checks run

`ruff check` clean; `pytest` 64 tests, all passing (the LightSim2Grid agreement test is skipped when the library is blocked); environment validation 14/14; CI workflow covers lint, tests, validation and two-update smokes for MAPPO, MOPPO and the constrained agent.
