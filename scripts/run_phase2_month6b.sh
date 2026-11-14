#!/usr/bin/env bash
# Month-6 remainder at 250k steps (laptop throughput ~240 steps/s per process at 10-12 parallel):
#   A  Phase-1 baselines (efficiency reward) ppo/ippo/mappo x 5 seeds, population 42   (m3-t9)
#   C  profile robustness: mappo (efficiency) and joint, seed 0, populations 0..4       (m6-t4)
#   M  action-mask shield: mappo + mask (no Lagrangian) and joint + mask x 3 seeds, pop 42 (m6-t1)
# Usage: PYTHON=.venv/Scripts/python bash scripts/run_phase2_month6b.sh [PAR] [STEPS]
set -uo pipefail
cd "$(dirname "$0")/.."
PAR="${1:-12}"; STEPS="${2:-250000}"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/runs_m6
RUN_ROOT=results/runs_m6
JOINT='agent.constraints=[voltage,loading,comfort,fairness]'
running() { ps -ef | grep "experiments/train.py" | grep -v grep | wc -l; }
launch() {
  local tag="$1"; shift
  while [ "$(running)" -ge "$PAR" ]; do sleep 10; done
  echo "[$(date -u +%FT%TZ)] start $tag"
  "$PY" experiments/train.py "$@" run_root="$RUN_ROOT" train.total_timesteps="$STEPS" \
      train.eval_every=25 train.checkpoint_every=0 tracking.backend=none > "results/logs/m6_${tag}.log" 2>&1 &
  sleep 2
}
for seed in 0 1 2; do
  launch "mask_p42_s${seed}" +experiment=fairness_safety agent=mappo agent.action_mask=true env.data.population=42 seed="$seed" run_tag=mask_p42
  launch "jointmask_p42_s${seed}" +experiment=fairness_safety "$JOINT" agent.action_mask=true env.data.population=42 seed="$seed" run_tag=jointmask_p42
done
for pop in 0 1 2 3 4; do
  launch "joint_pop${pop}" +experiment=fairness_safety "$JOINT" env.data.population="$pop" seed=0 run_tag="joint_pop${pop}"
  launch "eff_pop${pop}"   +experiment=baseline_ieee14 agent=mappo env.data.population="$pop" seed=0 run_tag="eff_pop${pop}"
done
for seed in 0 1 2 3 4; do
  for agent in mappo ippo ppo; do
    launch "${agent}_eff_p42_s${seed}" +experiment=baseline_ieee14 agent="$agent" env.data.population=42 seed="$seed" run_tag=eff_p42
  done
done
while [ "$(running)" -gt 0 ]; do sleep 20; done
echo "[$(date -u +%FT%TZ)] ALL DONE" | tee -a results/logs/m6_all.log
