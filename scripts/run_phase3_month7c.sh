#!/usr/bin/env bash
# Month-7 follow-up (m7-t6/t7): public pre-training, then private fine-tuning.
#   stage 1  fed_public_pop0   non-private FedAvg on synthetic population 0 (public by construction)
#   stage 2  fed_dp_e*_pub     DP fine-tuning on the private population 42 at epsilon 1 and 0.5,
#                              initialised from the stage-1 weights of the same seed
# The stage-1 model scored on population 42 without fine-tuning is the epsilon = 0 control.
# Usage: PYTHON=.venv/Scripts/python bash scripts/run_phase3_month7c.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/runs_m7c
for seed in 0 1 2; do
  "$PY" experiments/train.py +experiment=federated env.data.population=0 seed="$seed" \
      run_tag=fed_public_pop0 run_root=results/runs_m7c > "results/logs/m7c_public_s${seed}.log" 2>&1 &
done
wait
for seed in 0 1 2; do
  for eps in 1 0.5; do
    "$PY" experiments/train.py +experiment=federated agent.dp.enabled=true agent.dp.target_epsilon="$eps" \
        agent.dp_seed="$seed" seed="$seed" \
        init_from="results/runs_m7c/ippo_fed/seed${seed}_fed_public_pop0/checkpoints/final.pt" \
        run_tag="fed_dp_e${eps}_pub" run_root=results/runs_m7c > "results/logs/m7c_dp${eps}_s${seed}.log" 2>&1 &
  done
done
wait
echo "[$(date -u +%FT%TZ)] ALL DONE (month7c)" | tee -a results/logs/m7_all.log
