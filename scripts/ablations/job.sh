#!/bin/bash
# One zin DQN run with his defaults plus the given flags, then its 3 tests in parallel.
# usage: scripts/ablations/job.sh <repo> <venv> <seed> <tag> <out dir> [extra train flags]
REPO=$1; VENV=$2; SEED=$3; TAG=$4; OUT=$5; shift 5
cd $REPO
. $VENV/bin/activate
export OMP_NUM_THREADS=3 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
mkdir -p logs
RUN="python scripts/ablations/run.py"
NAME=dqn_${TAG}_seed$SEED
echo "host $(hostname) commit $(git describe --always --dirty 2>/dev/null) name $NAME flags $*"
$RUN train --seed $SEED --tag $TAG --threads 3 --total_steps 2000000 --out $OUT "$@" > logs/${NAME}.log 2>&1
echo "train exit $?"
CK=checkpoints/dqn/$NAME
$RUN test ${CK}_final.pt > logs/${NAME}_test_final.log 2>&1 &
$RUN test ${CK}_best.pt > logs/${NAME}_test_best.log 2>&1 &
$RUN test ${CK}_final.pt --sticky 0 > logs/${NAME}_test_sticky0.log 2>&1 &
wait
ls $OUT/$NAME
