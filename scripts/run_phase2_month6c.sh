#!/usr/bin/env bash
# Month-6 scale and real-data runs (m6-t1 / m6-t3 / m6-t4):
#   IEEE-118, 60 agents, 100k steps: unconstrained, mask shield, joint Lagrangian           (m6-t1)
#   Low Carbon London households (real ACORN-stratified profiles) on IEEE-14, 250k steps:
#     unconstrained, joint Lagrangian, mask shield x 3 seeds                                 (m6-t4)
# Needs data/processed/lcl_profiles.npz (scripts/build_lcl_dataset.py) for the LCL part.
# Usage: PYTHON=.venv/Scripts/python bash scripts/run_phase2_month6c.sh [PAR] [what: all|ieee118|lcl]
set -uo pipefail
cd "$(dirname "$0")/.."
PAR="${1:-10}"; WHAT="${2:-all}"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/runs_m6 results/runs_m6_118
JOINT='agent.constraints=[voltage,loading,comfort,fairness]'
running() { ps -ef | grep "experiments/train.py" | grep -v grep | wc -l; }
launch() {  # tag run_root steps args...
  local tag="$1" root="$2" steps="$3"; shift 3
  while [ "$(running)" -ge "$PAR" ]; do sleep 10; done
  echo "[$(date -u +%FT%TZ)] start $tag"
  "$PY" experiments/train.py "$@" run_root="$root" train.total_timesteps="$steps" \
      train.eval_every=25 train.checkpoint_every=0 tracking.backend=none > "results/logs/m6_${tag}.log" 2>&1 &
  sleep 2
}
if [ "$WHAT" = all ] || [ "$WHAT" = ieee118 ]; then
  launch unc118   results/runs_m6_118 100000 +experiment=fairness_safety env=ieee118 agent=mappo seed=0 run_tag=unc118
  launch mask118  results/runs_m6_118 100000 +experiment=fairness_safety env=ieee118 agent=mappo agent.action_mask=true seed=0 run_tag=mask118
  launch joint118 results/runs_m6_118 100000 +experiment=fairness_safety env=ieee118 "$JOINT" seed=0 run_tag=joint118
fi
if [ "$WHAT" = all ] || [ "$WHAT" = lcl ]; then
  for seed in 0 1 2; do
    launch "unc_lcl_s${seed}"   results/runs_m6 250000 +experiment=fairness_safety agent=mappo env.data.source=lcl env.data.population=42 seed="$seed" run_tag=unc_lcl
    launch "joint_lcl_s${seed}" results/runs_m6 250000 +experiment=fairness_safety "$JOINT" env.data.source=lcl env.data.population=42 seed="$seed" run_tag=joint_lcl
    launch "mask_lcl_s${seed}"  results/runs_m6 250000 +experiment=fairness_safety agent=mappo agent.action_mask=true env.data.source=lcl env.data.population=42 seed="$seed" run_tag=mask_lcl
  done
fi
while [ "$(running)" -gt 0 ]; do sleep 20; done
echo "[$(date -u +%FT%TZ)] ALL DONE (month6c $WHAT)" | tee -a results/logs/m6_all.log
