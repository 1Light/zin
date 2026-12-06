#!/bin/bash
# One zin DQN run with OUR exploration (fixed eps 0.2, 100-episode warm-up), then its 3 tests in parallel.
# usage: scripts/ablations/job_our_exploration.sh <repo> <venv> <seed> <tag> [extra train flags]
#   formal:    scripts/ablations/job_our_exploration.sh REPO VENV 0 oureps
#   life loss: scripts/ablations/job_our_exploration.sh REPO VENV 0 lifeloss_oureps --life_loss_terminal
REPO=$1; VENV=$2; SEED=$3; TAG=$4; shift 4
cd $REPO
. $VENV/bin/activate
export OMP_NUM_THREADS=3 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
mkdir -p logs
RUN="python scripts/ablations/run.py"
NAME=dqn_${TAG}_seed$SEED
echo "host $(hostname) commit $(git describe --always --dirty) name $NAME"
# his formal settings (results/dqn/best_config.json) except exploration: eps fixed at 0.2, 100 warm-up
# episodes instead of 50k warm-up steps with eps 1.0 -> 0.01 over 250k steps
$RUN train --seed $SEED --tag $TAG --threads 3 --total_steps 2000000 --out results/dqn_oureps \
    --eps_fixed 0.2 --warmup_episodes 100 --learning_starts 0 "$@" > logs/${NAME}.log 2>&1
echo "train exit $?"
CK=checkpoints/dqn/$NAME
$RUN test ${CK}_final.pt > logs/${NAME}_test_final.log 2>&1 &
$RUN test ${CK}_best.pt > logs/${NAME}_test_best.log 2>&1 &
$RUN test ${CK}_final.pt --sticky 0 > logs/${NAME}_test_sticky0.log 2>&1 &
wait
ls results/dqn_oureps/$NAME
