#!/usr/bin/env bash
# Evaluate the December evidence batch (scripts/run_december_plan.sh) on four sets of days.
# Homes are never the training homes. The locked test split is not touched.
#
#   dec            London validation weekdays (36)    - the set the reward was chosen on
#   dec_weekend    London winter weekend days (14)    - never used for any choice
#   dec_trainwin   validation homes on the training winter, every second day (39)
#   dec_ausgrid66  Australian homes, all 66 validation days, no retraining
#
# Baselines, timetable and optimum for the last three: the base_* tables, made with
#   python experiments/feeder_benchmark.py --split val --time-limit 20 --set "data={...}" --tag base_<set>
# Usage: bash scripts/evaluate_december_plan.sh [runs_root]
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/Scripts/python}"
RUNS="${1:-results/runs_dec}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONWARNINGS=ignore
mkdir -p results/logs_dec
LCL="source: lcl_daily, path: null, population: 0, split: val, cluster_size: 40, flex_shares: null"
AUS="source: ausgrid, path: null, population: 0, split: val, cluster_size: 15, flex_shares: null"
B="experiments/feeder_benchmark.py --split val --no-oracle --runs $RUNS"
$PY $B --tag dec > results/logs_dec/bench_dec.log 2>&1 &
$PY $B --set "data={$LCL, day_kind: weekend}" --tag dec_weekend > results/logs_dec/bench_dec_weekend.log 2>&1 &
$PY $B --stride 2 --set "data={$LCL, days_of: train}" --tag dec_trainwin > results/logs_dec/bench_dec_trainwin.log 2>&1 &
$PY $B --set "data={$AUS}" --tag dec_ausgrid66 > results/logs_dec/bench_dec_ausgrid66.log 2>&1 &
wait
$PY experiments/feeder_summary.py --tags baselines dec --out dec_stats_val > results/logs_dec/stats_val.log 2>&1
for s in weekend trainwin ausgrid66; do
  $PY experiments/feeder_summary.py --tags base_$s dec_$s --out dec_stats_$s > results/logs_dec/stats_$s.log 2>&1
done
echo "evaluation done"; ls results/tables | grep dec_stats
