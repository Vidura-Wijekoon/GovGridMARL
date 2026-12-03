#!/usr/bin/env bash
# Month-7 follow-up on real households (m7-t7/t11): does private fine-tuning add anything when the
# private data differ from the public data? Private population: Low Carbon London (env.data.source=lcl).
#   fed_lcl             non-private FedAvg on the London households              (reference)
#   fed_dp_e1_lcl       DP at epsilon 1 from scratch
#   fed_dp_e1_pub_lcl   DP at epsilon 1, initialised from the public synthetic model of run_phase3_month7c.sh
# The public model scored on the London households without fine-tuning is the epsilon = 0 control.
# Usage: PYTHON=.venv/Scripts/python bash scripts/run_phase3_month7d.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/runs_m7d
LCL="env.data.source=lcl env.data.population=42 run_root=results/runs_m7d"
DP="agent.dp.enabled=true agent.dp.target_epsilon=1.0"
for seed in 0 1 2; do
  "$PY" experiments/train.py +experiment=federated $LCL seed="$seed" run_tag=fed_lcl \
      > "results/logs/m7d_fed_s${seed}.log" 2>&1 &
  "$PY" experiments/train.py +experiment=federated $LCL $DP agent.dp_seed="$seed" seed="$seed" \
      run_tag=fed_dp_e1_lcl > "results/logs/m7d_dp1_s${seed}.log" 2>&1 &
  "$PY" experiments/train.py +experiment=federated $LCL $DP agent.dp_seed="$seed" seed="$seed" \
      init_from="results/runs_m7c/ippo_fed/seed${seed}_fed_public_pop0/checkpoints/final.pt" \
      run_tag=fed_dp_e1_pub_lcl > "results/logs/m7d_dp1pub_s${seed}.log" 2>&1 &
done
wait
echo "[$(date -u +%FT%TZ)] ALL DONE (month7d)" | tee -a results/logs/m7_all.log
