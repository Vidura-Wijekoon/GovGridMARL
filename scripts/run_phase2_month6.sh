#!/usr/bin/env bash
# Month-6 consolidation runs (m3-t9 closed here, m6-t4): 500k env-steps each.
#   A  Phase-1 baselines (efficiency reward) ppo/ippo/mappo x 5 seeds, population 42      (m3-t9)
#   B  Phase-2 unconstrained (lambda = 2) and joint constrained agent x 5 seeds, pop 42   (five-seed confirmation)
#   C  profile robustness: mappo (efficiency) and joint, seed 0, populations 0..4          (m6-t4)
#   D  joint agent with gap/fraction shaping, seed 0, populations 0..2                     (peak-target item)
# Usage: PYTHON=.venv/Scripts/python bash scripts/run_phase2_month6.sh [PAR] [STEPS]
set -uo pipefail
cd "$(dirname "$0")/.."
PAR="${1:-10}"; STEPS="${2:-500000}"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
mkdir -p results/logs results/runs_m6
RUN_ROOT=results/runs_m6
JOINT='agent.constraints=[voltage,loading,comfort,fairness]'
jobs_running() { jobs -rp | wc -l; }
launch() {
  local tag="$1"; shift
  while [ "$(jobs_running)" -ge "$PAR" ]; do sleep 5; done
  echo "[$(date -u +%FT%TZ)] start $tag"
  "$PY" experiments/train.py "$@" run_root="$RUN_ROOT" train.total_timesteps="$STEPS"       train.eval_every=25 train.checkpoint_every=0 tracking.backend=none > "results/logs/m6_${tag}.log" 2>&1 &
}
for seed in 0 1 2 3 4; do
  launch "joint_p42_s${seed}" +experiment=fairness_safety "$JOINT" env.data.population=42 seed="$seed" run_tag=joint_p42
  launch "unc_p42_s${seed}"   +experiment=fairness_safety agent=mappo env.data.population=42 seed="$seed" run_tag=unc_p42
done
for pop in 0 1 2 3 4; do
  launch "joint_pop${pop}" +experiment=fairness_safety "$JOINT" env.data.population="$pop" seed=0 run_tag="joint_pop${pop}"
  launch "eff_pop${pop}"   +experiment=baseline_ieee14 agent=mappo env.data.population="$pop" seed=0 run_tag="eff_pop${pop}"
done
for pop in 0 1 2; do
  launch "jointgap_pop${pop}" +experiment=fairness_safety "$JOINT" env.fairness_form=gap env.fairness_basis=fraction       env.data.population="$pop" seed=0 run_tag="jointgap_pop${pop}"
done
for seed in 0 1 2 3 4; do
  for agent in mappo ippo ppo; do
    launch "${agent}_eff_p42_s${seed}" +experiment=baseline_ieee14 agent="$agent" env.data.population=42 seed="$seed" run_tag=eff_p42
  done
done
wait
echo "[$(date -u +%FT%TZ)] ALL DONE" | tee -a results/logs/m6_all.log
