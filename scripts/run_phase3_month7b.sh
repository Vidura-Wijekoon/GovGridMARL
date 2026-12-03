#!/usr/bin/env bash
# Month-7 follow-up at epsilon = 1 (m7-t7): two standard remedies that cost no privacy.
#   fed_dp_e1_decay  step-size decay 0.99 per round
#   fed_dp_e1_big    256 household-days per client and round (noise on the mean halves) + decay
# Usage: PYTHON=.venv/Scripts/python bash scripts/run_phase3_month7b.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/runs_m7b
DP="agent.dp.enabled=true agent.dp.target_epsilon=1.0 agent.dp.lr_decay=0.99"
for seed in 0 1 2; do
  "$PY" experiments/train.py +experiment=federated $DP agent.dp_seed="$seed" seed="$seed" \
      run_tag=fed_dp_e1_decay run_root=results/runs_m7b > "results/logs/m7b_decay_s${seed}.log" 2>&1 &
  "$PY" experiments/train.py +experiment=federated $DP agent.dp_seed="$seed" seed="$seed" \
      train.n_envs=64 train.total_timesteps=1200000 \
      run_tag=fed_dp_e1_big run_root=results/runs_m7b > "results/logs/m7b_big_s${seed}.log" 2>&1 &
done
wait
echo "[$(date -u +%FT%TZ)] ALL DONE (month7b)" | tee -a results/logs/m7_all.log
