#!/usr/bin/env bash
# December 2026 revision: learners on the 33-bus feeder with real London days.
#   mask      MAPPO + comfort shield
#   gridmask  MAPPO-Lagrangian on voltage and loading + comfort shield (the governed design)
#   ippo mask independent learners + comfort shield (does coordination matter now?)
# Usage: bash scripts/run_revision_feeder.sh [steps] [seeds...]
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
STEPS=${1:-200000}; shift || true
SEEDS=${*:-0 1 2}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p results/logs_feeder
for s in $SEEDS; do
  $PY experiments/train.py +experiment=feeder_real agent.action_mask=true seed=$s run_tag=mask train.total_timesteps=$STEPS > results/logs_feeder/mask_s$s.log 2>&1 &
  $PY experiments/train.py +experiment=feeder_real agent=mappo_lagrangian agent.action_mask=true 'agent.constraints=[voltage,loading]' seed=$s run_tag=gridmask train.total_timesteps=$STEPS > results/logs_feeder/gridmask_s$s.log 2>&1 &
  $PY experiments/train.py +experiment=feeder_real agent=ippo agent.action_mask=true seed=$s run_tag=mask train.total_timesteps=$STEPS > results/logs_feeder/ippo_mask_s$s.log 2>&1 &
done
wait
grep -h "Done in" results/logs_feeder/*.log
