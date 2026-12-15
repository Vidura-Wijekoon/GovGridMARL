#!/usr/bin/env bash
# Why does the fixed timetable beat the learners on London days? Three experiments
# (docs/reports/timetable_gap.md). All: MAPPO + comfort shield on the 33-bus feeder.
#   long        H1 too little training: 400k more steps on top of the 200k runs (600k in total)
#   sep         H2 no taking of turns:  one network per agent instead of one shared network
#   peakonly    H3 different goal (a):  reward = peak term only (no cost, comfort, fairness terms)
#   runmax      H3 different goal (b):  reward = reduction of the day's actual peak, nothing else
#   sep_runmax  H2 + H3 together
#   runmax_g1   H3 (c): runmax without discounting (gamma = 1): with gamma < 1 an early fall of the
#               running maximum is worth more than its later repayment, so the learner also
#               curtails at midnight and on the morning rise
# Usage: [VARIANTS="long sep ..."] bash scripts/run_timetable_gap.sh [seeds...]
# Each process needs about 0.6 GB of memory; 12 at a time is the limit on a 32 GB laptop.
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
SEEDS=${*:-0 1 2}
VARIANTS=${VARIANTS:-long sep peakonly runmax sep_runmax}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/logs_gap
BASE="experiments/train.py +experiment=feeder_real agent.action_mask=true run_root=results/runs_gap"
PEAK="reward.weights.cost=0 reward.weights.comfort=0 reward.weights.fairness=0"
for s in $SEEDS; do
  for v in $VARIANTS; do
    case $v in
      long)       ARGS="train.total_timesteps=400000 init_from=results/runs_feeder/mappo/seed${s}_mask/checkpoints/final.pt" ;;
      sep)        ARGS="train.total_timesteps=200000 agent.share_params=false" ;;
      peakonly)   ARGS="train.total_timesteps=200000 $PEAK" ;;
      runmax)     ARGS="train.total_timesteps=200000 env.peak_form=runmax $PEAK" ;;
      sep_runmax) ARGS="train.total_timesteps=200000 env.peak_form=runmax $PEAK agent.share_params=false" ;;
      runmax_g1)  ARGS="train.total_timesteps=200000 env.peak_form=runmax $PEAK agent.gamma=1.0" ;;
      *) echo "unknown variant $v"; exit 1 ;;
    esac
    $PY $BASE seed=$s run_tag=$v $ARGS > results/logs_gap/${v}_s$s.log 2>&1 &
  done
done
wait
grep -H "Done in" results/logs_gap/*_s*.log
