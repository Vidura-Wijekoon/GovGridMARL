# GovGridMARL

**Governance-Aware Multi-Agent Reinforcement Learning for Residential Smart-Grid Demand Response**

[![CI](https://github.com/Vidura-Wijekoon/GovGridMARL/actions/workflows/ci.yml/badge.svg)](https://github.com/Vidura-Wijekoon/GovGridMARL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> MSc thesis codebase. A constrained multi-agent RL framework for residential
> demand response that is **safe, fair, private, explainable, and auditable** —
> with a runtime governance layer aligned to the EU AI Act.

---

## Overview

Most multi-agent RL (MARL) work on smart-grid demand response optimises for
**efficiency only** (peak shaving, cost). GovGridMARL closes the resulting
**governance gap** by training MARL agents under explicit fairness and safety
constraints, protecting household privacy with federated learning and
differential privacy, explaining every curtailment decision with SHAP, and
recording decisions in a tamper-evident audit log mapped to EU AI Act Annex IV.

Household agents act on a simulated network wrapped as a **PettingZoo** parallel
environment with an AC power flow at every step. The main benchmark since December 2026
is the **IEEE 33-bus distribution feeder** driven by real household days (London and
Australia); the IEEE-14 and IEEE-118 cases from Phases 1 and 2 remain available. Power flow
uses a NumPy Newton-Raphson solver validated against **pandapower**. Learners (PPO, IPPO,
**MAPPO**, constrained and federated variants) are compared against a rule, a fixed
timetable and a perfect-foresight optimum with a proven bound.

## Research questions

1. Can constrained MARL meet hard **safety** limits (voltage, no-blackout)
   while delivering meaningful peak reduction?
2. What is the **efficiency–fairness** trade-off, and can we reach
   Jain ≥ 0.85 with ≥ 15 % peak reduction?
3. Can **federated learning + differential privacy** retain performance at
   ε ≤ 1.0 while resisting membership/occupancy inference?
4. Can decisions be **explained** (SHAP fidelity ≥ 90 %) and **audited**
   (100 % coverage) to satisfy emerging AI-governance regulation?

## Milestones (phase gates)

| Phase | Milestone |
|---|---|
| P1 — Foundation & Baseline | Review ≥ 50 papers; baseline MARL converges on IEEE-14 |
| P2 — Fairness & Safety | Jain ≥ 0.85; ≥ 15 % peak cut; zero safety violations |
| P3 — Privacy, XAI & Audit | DP ε ≤ 1.0; SHAP fidelity ≥ 90 %; audit log 100 % coverage |
| P4 — Integration & Compliance | End-to-end pipeline passes; EU AI Act Annex IV checklist met |
| P5 — Submission | Thesis submitted; repo public with CI passing |

See [`docs/roadmap.md`](docs/roadmap.md) for the full 12-month, 180-task plan.

## Repository structure

```text
GovGridMARL/
├── src/govgridmarl/        # core library (installable package)
│   ├── agents/             # ppo_core + PPO/IPPO/MAPPO, MOPPO, Lagrangian/PID-Lagrangian, heuristics [impl]
│   ├── fairness/           # Jain (kWh / relative), Gini, group & vulnerability metrics  [impl]
│   ├── safety/             # constraint costs (voltage/thermal/comfort/fairness), N-1 [impl]
│   ├── privacy/            # FedAvg + DP-SGD + privacy accountant, attacks      [impl]
│   ├── explainability/     # Shapley / LIME attribution, fidelity               [impl]
│   ├── governance/         # tamper-evident audit log, Annex IV map     [impl]
│   ├── baselines/          # perfect-foresight optimum (MILP), fixed timetable  [impl]
│   ├── data/               # synthetic generator + London (LCL) and Ausgrid real-day loaders [impl]
│   ├── training/           # trainer: rollouts, GAE, PPO, eval, logging       [impl]
│   ├── evaluation/         # metrics, Pareto tools, robust statistics, gate targets [impl]
│   └── utils/              # seeding, logging                           [impl]
├── envs/govgrid_envs/      # GridMARLEnv (PettingZoo); IEEE-14, IEEE-118, 33-bus feeder; fast PF [impl]
├── configs/                # Hydra config tree (env / agent / reward / ...)
├── experiments/            # train.py, evaluate*.py, feeder_benchmark.py, timetable_gap.py, grid_replay.py, ...
├── tests/                  # 90 tests: env, agents, fairness, safety, privacy, explanations, audit, real-day feeder
├── scripts/                # dataset builders, run_*.sh batches, validate_env.py, status pages, smoke checks
├── docs/                   # roadmap, design/, data/, thesis/, reports/, status/ (demo page)
├── data/                   # raw / interim / processed  (git-ignored)
├── results/                # run outputs                (git-ignored)
├── .github/workflows/      # CI (lint + tests)
├── environment.yml         # conda env (pinned in task m1-t2)
├── pyproject.toml          # packaging + tooling (ruff/black/pytest/mypy)
├── Start_Show.bat          # one-click demo (Windows); scripts/showcase.py elsewhere
├── Makefile · CITATION.cff · CONTRIBUTING.md · CHANGELOG.md · LICENSE
```

`[impl]` = working reference implementation today; other modules are
documented stubs scheduled to their roadmap month.

## Installation

```bash
git clone https://github.com/Vidura-Wijekoon/GovGridMARL.git
cd GovGridMARL

# Option A — conda (recommended; full research stack)
conda env create -f environment.yml
conda activate govgridmarl

# Option B — uv (fast) or pip, from the pinned lock
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.lock && uv pip install -e .

# One-shot helper (auto-detects conda/uv/pip)
bash scripts/setup_env.sh
```

Dependencies are fully pinned (task **m1-t2**): `environment.yml` (conda) and
`requirements.lock` (179-package transitive closure, resolved for Python 3.11
/ Linux) — both validated by an IEEE-14 power-flow run. Edit `requirements.in`
and recompile with
`uv pip compile requirements.in -o requirements.lock --python-version 3.11 --python-platform linux`.
`torch==2.12.0` ships CUDA 13 wheels; for CPU-only or another CUDA, install
torch from the matching [PyTorch index](https://pytorch.org/get-started/locally/).

## Quickstart

**Kick-start demo (Windows):** double-click **`Start_Show.bat`** in the repo root. It
activates `.venv`, checks the stack, replays one evaluation day on the IEEE-14 grid with
the no-control / rule-based / trained MAPPO policies, rebuilds the interactive status page
(`docs/status/govgridmarl_status.html`) and opens it in your browser. Everywhere else:
`python scripts/showcase.py` (add `--validate` to run the 14-check environment validation
first, `--train` to also run a 2-minute MAPPO smoke training).

```bash
pytest                                   # 90 tests (a few need the processed datasets and skip without them)
python scripts/validate_env.py           # m2-t14: 14 environment checks -> results/logs/
python experiments/train.py +experiment=baseline_cloud agent=mappo seed=0   # 120k steps, ~6 min CPU
python experiments/train.py -m +experiment=baseline_ieee14 agent=ppo,ippo,mappo seed=0,1,2,3,4  # full protocol
python experiments/evaluate.py           # tables, figures, Phase-1 gate verdict
make dashboard                           # MLflow UI at http://127.0.0.1:5000
```

```python
from govgrid_envs import GridMARLEnv
env = GridMARLEnv(n_households=14, seed=42)          # PettingZoo ParallelEnv, AC power flow each step
obs, _ = env.reset(seed=0)
obs, rew, term, trunc, info = env.step({a: 2 for a in env.agents})   # everyone curtails 30 % of flexible load
info["household_0"]["loading_max"], info["household_0"]["team_reward"]
```

## Current status (December 2026)

Phase 3 of 5 (privacy, explainability, audit). Full snapshot: [`CURRENT_STAGE.md`](CURRENT_STAGE.md).

In December the evaluation moved to real household days on the IEEE 33-bus feeder, with
households and days split into train / validation / test and the **test split locked**
(not yet opened). Results below are on validation homes that were never used in training:
ten training seeds, four sets of days. Peak cut in %, with the share of the proven optimum.

| Controller | London validation | London weekends | London, other winter | Australia (no retraining) |
|---|---|---|---|---|
| Perfect-foresight optimum | 14.69 | 15.78 | 15.51 | 16.89 |
| IPPO (independent learners) | 12.81 (87 %) | 13.64 (86 %) | 13.41 (86 %) | 12.36 (73 %) |
| MAPPO, shared network | 11.88 (81 %) | 13.09 (83 %) | 12.33 (80 %) | 12.20 (72 %) |
| Fixed timetable | 12.36 (84 %) | 13.57 (86 %) | 12.99 (84 %) | 7.40 (44 %) |
| Rule + shield | 7.06 (48 %) | 8.04 (51 %) | 7.21 (46 %) | 7.53 (45 %) |

What did not carry over to this setting: the voltage constraint makes results worse,
federated learning and differential privacy cost peak reduction, and explanation fidelity is
74 to 78 % against a 90 % target. These results have not yet been reviewed by the supervisor.

* Evidence and method: [`docs/reports/december_evidence.md`](docs/reports/december_evidence.md),
  [`docs/reports/timetable_gap.md`](docs/reports/timetable_gap.md),
  [`docs/reports/data_and_stack_revision.md`](docs/reports/data_and_stack_revision.md).
* Reproduce: `scripts/build_lcl_daily.py`, `scripts/build_ausgrid_dataset.py`, then
  `scripts/run_december_plan.sh` and `scripts/evaluate_december_plan.sh`.
* Local status page and grid replay: `python scripts/revision_dashboard.py`.

## Direction

**Proposal for the January 2027 progress review** (to be agreed with the supervisor):

* Adopt the 33-bus feeder with real household days as the reference setting, and report
  results as a share of the proven optimum instead of against a fixed 15 % target.
* Headline controller: independent learners (IPPO) with the comfort shield and the
  daily-peak reward.
* Report the voltage constraint, the privacy cost and the explanation fidelity on this
  setting as negative findings.

**Open questions the next experiments address:**

* Why a shared critic costs about one point of peak reduction here.
* Why the voltage constraint raises the number of low-voltage half-hours.
* Whether public pre-training rescues the privacy result on the feeder.
* Known limits: one feeder, one country for training, one family of learners (all PPO
  variants), and an assumed flexible share of load. The locked test split is opened once,
  for the final table.

**Planned work:**

| When | Work |
|---|---|
| January 2027 | Month 8, tasks 6–10: explanation wording, a real-time explainer, latency, explanations on all seeds, fidelity for non-default decisions |
| February 2027 | Audit log with 100 % decision coverage, runtime guardrail, EU AI Act Annex IV mapping |
| March–April 2027 | Integration and compliance (Phase 4) |
| May 2027 | Submission (Phase 5) |

Pending from the supervisor: the Phase-2 gate sign-off and the review of the December
revision. Details and the decisions waiting: [`CURRENT_STAGE.md`](CURRENT_STAGE.md), sections 7 and 8.

## Phase-1 status (6 Sep 2026)

Phase-1 gate **PASS**: MAPPO reaches 15.5 ± 0.3 % peak reduction on 20 held-out days
(rule-based DR 15.0 %), but Jain 0.66 and comfort violations in 29 % of hours — the
efficiency-only gap that Phase 2 closes. See `docs/reports/phase1_milestone_report.md`,
`results/figures/`, and the interactive page `docs/status/govgridmarl_status.html` (power-flow analysis, bus-selection evidence, energy-share scenarios). Electrical basis: `docs/design/grid_electrical_basis.md`.

## Tech stack

PyTorch · PettingZoo · Grid2Op · pandapower · SHAP / LIME · Opacus (DP) ·
Hydra · Weights & Biases / MLflow · pytest · ruff · black.

## Datasets

Low Carbon London (5,566 London households, half-hourly), Ausgrid solar homes (300
Australian homes) and the UCI individual-household set, plus reproducible synthetic profiles.
Data is **not** committed — see [`data/README.md`](data/README.md) for access and the build scripts.

## Development

```bash
make lint     # ruff + black --check + mypy
make test     # pytest
make format   # auto-fix
pre-commit install
```

CI runs lint + tests on every push and PR (Python 3.10 / 3.11).

## Citation

If you use this work, please cite it via [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE). © 2026 Vidura.

## Acknowledgements

MSc thesis project (Jun 2026 – May 2027), conducted under academic supervision.
Built on the open-source RL, power-systems, and AI-governance ecosystems.

## Experiment tracking (m1-t4)

Runs are tracked with **MLflow** (local SQLite store, no cloud account) via
`govgridmarl.utils.tracking.Tracker`, configured in `configs/config.yaml`
(`tracking:` block). Hydra composes the config; every run's parameters and
metrics land in `mlflow.db` at the repo root.

```bash
# log any run (training entrypoint or smoke job)
python experiments/train.py                          # single run
python experiments/train.py -m agent=ippo,mappo seed=0,1,2   # Hydra sweep
python scripts/smoke_train.py --track                # GPU smoke job

# view the dashboard -> http://127.0.0.1:5000
make dashboard        # = mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Switch backends per-run without code changes:
`python experiments/train.py tracking.backend=wandb` (needs `wandb login`)
or `tracking.backend=none` to disable.
