#!/usr/bin/env bash
# Month-7 federated learning and differential privacy runs (m7-t3, t7, t8, t11):
#   cen_ippo   centralised IPPO + comfort mask (same network, same data volume)   reference
#   fed        FedAvg over 14 household clients, no privacy noise
#   fed_dp_e*  FedAvg + record-level DP-SGD at epsilon in {8, 3, 1, 0.5} per household-day
# All on IEEE-14, reference population 42, 600k steps, 3 seeds (18 runs).
# Usage: PYTHON=.venv/Scripts/python bash scripts/run_phase3_month7.sh [PAR] [SEEDS]
set -uo pipefail
cd "$(dirname "$0")/.."
PAR="${1:-9}"; SEEDS="${2:-0 1 2}"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/runs_m7
running() { ps -ef | grep "experiments/train.py" | grep -v grep | wc -l; }
launch() {  # tag args...
  local tag="$1"; shift
  while [ "$(running)" -ge "$PAR" ]; do sleep 10; done
  echo "[$(date -u +%FT%TZ)] start $tag"
  "$PY" experiments/train.py +experiment=federated "$@" run_root=results/runs_m7 \
      > "results/logs/m7_${tag}.log" 2>&1 &
  sleep 2
}
for seed in $SEEDS; do
  launch "cen_s${seed}" agent=ippo agent.action_mask=true 'agent.hidden=[64,64]' seed="$seed" run_tag=cen_ippo
  launch "fed_s${seed}" seed="$seed" run_tag=fed
  for eps in 8 3 1 0.5; do
    launch "dp${eps}_s${seed}" agent.dp.enabled=true agent.dp.target_epsilon="$eps" agent.dp_seed="$seed" \
        seed="$seed" run_tag="fed_dp_e${eps}"
  done
done
while [ "$(running)" -gt 0 ]; do sleep 20; done
echo "[$(date -u +%FT%TZ)] ALL DONE (month7)" | tee -a results/logs/m7_all.log
