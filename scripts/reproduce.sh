#!/usr/bin/env bash
# One-command reproduction of every experiment up to the current checkpoint (task m6-t7).
#
#   PYTHON=.venv/Scripts/python bash scripts/reproduce.sh            # everything (~8-10 h on the laptop)
#   PYTHON=... bash scripts/reproduce.sh checks                      # tests + environment validation only
#   PYTHON=... bash scripts/reproduce.sh data phase2 month6 report   # chosen stages, in order
#
# Stages
#   checks   lint, unit tests, environment validation, power-flow analysis
#   data     real data: download Low Carbon London + UCI household, build processed profiles
#   phase1   3 learners x 3 seeds x 120k (cloud profile) + evaluate.py            (Month 3)
#   phase2   Month-4 fairness sweep + MOPPO, Month-5 Lagrangian batches, evaluations
#   month6   five-seed confirmation, populations, mask shield, IEEE-118, real-data runs, consolidation
#   month7   federated + DP runs, public pre-training follow-up, evaluation, privacy attacks
#   month8   Shapley explanations, fidelity, LIME comparison
#   report   feasibility bounds, thesis build
# Every stage writes logs to results/logs and tables/figures to results/{tables,figures}.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
PAR="${PAR:-10}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/tables results/figures
STAGES=("$@"); [ ${#STAGES[@]} -eq 0 ] && STAGES=(checks data phase1 phase2 month6 month7 month8 report)
say() { echo; echo "=== [$(date -u +%FT%TZ)] $* ==="; }

for stage in "${STAGES[@]}"; do
  case "$stage" in
    checks)
      say "checks"
      "$PY" -m ruff check src envs experiments tests scripts
      "$PY" -m pytest -q -p no:warnings
      "$PY" scripts/validate_env.py | tail -2
      "$PY" scripts/grid_analysis.py | tail -2
      ;;
    data)
      say "real data (Low Carbon London, CC BY 4.0; UCI household, CC BY 4.0)"
      mkdir -p data/raw/lcl data/raw/uci_household
      [ -f data/raw/lcl/LCL-Partitioned.zip ] || curl -L -o data/raw/lcl/LCL-Partitioned.zip \
        "https://data.london.gov.uk/download/vqm0d/04feba67-f1a3-4563-98d0-f3071e3d56d1/Partitioned%20LCL%20Data.zip"
      [ -f data/raw/lcl/Tariffs.xlsx ] || curl -L -o data/raw/lcl/Tariffs.xlsx \
        "https://data.london.gov.uk/download/vqm0d/14855047-44c2-4856-8a48-e5649200e6ce/Tariffs.xlsx"
      [ -f data/raw/lcl/informations_households.csv ] || curl -L -o data/raw/lcl/informations_households.csv \
        "https://raw.githubusercontent.com/ambarishg/smart_meters/48ab7ffce83baf1284fd24f01ffffd8a792d3352/data/informations_households.csv"
      [ -f data/raw/uci_household/household_power_consumption.zip ] || curl -L -o data/raw/uci_household/household_power_consumption.zip \
        "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
      "$PY" scripts/build_lcl_dataset.py | tail -8
      ;;
    phase1)
      say "phase 1 baselines"
      PYTHON="$PY" bash scripts/run_baselines_cloud.sh
      "$PY" experiments/evaluate.py --energy-share | tail -3 || true
      ;;
    phase2)
      say "phase 2: fairness (Month 4)"
      PYTHON="$PY" bash scripts/run_phase2_month4.sh "$PAR"
      "$PY" scripts/fairness_feasibility.py | tail -3
      "$PY" experiments/pareto.py | tail -3 || true
      say "phase 2: safety (Month 5)"
      PYTHON="$PY" bash scripts/run_phase2_month5.sh "$PAR"
      PYTHON="$PY" bash scripts/run_phase2_month5b.sh "$PAR"
      "$PY" scripts/safety_feasibility.py | tail -2
      "$PY" experiments/evaluate_phase2.py | tail -3 || true
      ;;
    month6)
      say "month 6: confirmation, robustness, scale"
      PYTHON="$PY" bash scripts/run_phase2_month6.sh "$PAR" 500000
      PYTHON="$PY" bash scripts/run_phase2_month6b.sh "$PAR" 250000
      PYTHON="$PY" bash scripts/run_phase2_month6c.sh "$PAR"
      "$PY" experiments/consolidate_month6.py | tail -30
      ;;
    month7)
      say "month 7: federated learning and differential privacy"
      PYTHON="$PY" bash scripts/run_phase3_month7.sh "$PAR"
      PYTHON="$PY" bash scripts/run_phase3_month7b.sh
      PYTHON="$PY" bash scripts/run_phase3_month7c.sh
      "$PY" experiments/evaluate_month7.py | tail -60
      "$PY" experiments/privacy_attacks.py | tail -60
      ;;
    month8)
      say "month 8: explainability"
      "$PY" experiments/explain_policy.py | tail -80
      ;;
    report)
      say "thesis build"
      "$PY" scripts/build_thesis.py
      ;;
    *) echo "unknown stage: $stage"; exit 2 ;;
  esac
done
say "done: ${STAGES[*]}"
