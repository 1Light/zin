#!/bin/bash
#SBATCH -p long
#SBATCH --gres=gpu:1
#SBATCH -c 24
#SBATCH --mem=100G
#SBATCH -t 24:00:00
#SBATCH -o logs/slurm_%x_%j.out

# sbatch -J q_dqn          scripts/q_learning/run.sbatch dqn "0 1 2 3 4"
# sbatch -J q_ddqn         scripts/q_learning/run.sbatch dqn "0 1 2 3 4" --double
# sbatch -J q_notarget     scripts/q_learning/run.sbatch dqn "0 1 2" --tag notarget --target_update_every 1
# sbatch -J q_tune0        scripts/q_learning/run.sbatch dqn-tune 0
# sbatch -J q_sarsa        scripts/q_learning/run.sbatch sarsa

set -e
cd /home/imran.turganov/deep_learning_project/zin
VENV_TAR=${VENV_TAR:-$HOME/zin-venv.tar.zst}
ROOT=/tmp/zin-$SLURM_JOB_ID
mkdir -p $ROOT && tar -I zstd -xf "$VENV_TAR" -C $ROOT
trap "rm -rf $ROOT" EXIT
PY=$ROOT/zin-venv/bin/python
export OMP_NUM_THREADS=3
echo "host $(hostname) gpu $CUDA_VISIBLE_DEVICES commit $(git describe --always --dirty)"
MODE=$1
shift

if [ "$MODE" = dqn ]; then
    seeds=$1
    shift
    prefix=dqn
    if [[ " $* " == *" --double "* ]]; then prefix=ddqn; fi
    tag=$(echo " $* " | sed -n 's/.* --tag \([^ ]*\) .*/_\1/p')
    for s in $seeds; do
        $PY -m src.dqn.main train --seed $s --threads 3 "$@" > logs/${prefix}${tag}_seed$s.log 2>&1 &
    done
    wait
    for s in $seeds; do
        ckpt=checkpoints/dqn/${prefix}${tag}_seed$s
        ($PY -m src.dqn.main test ${ckpt}_final.pt
         $PY -m src.dqn.main test ${ckpt}_best.pt
         $PY -m src.dqn.main test ${ckpt}_final.pt --sticky 0) >> logs/${prefix}${tag}_test.log 2>&1 &
    done
    wait
fi

if [ "$MODE" = dqn-tune ]; then
    s=$1
    for c in "0.0001 100000 2000 100000" "0.00025 100000 2000 50000" "0.0001 250000 2000 50000" \
             "0.00025 250000 2000 100000" "0.0001 100000 10000 50000" "0.00025 100000 10000 100000" \
             "0.0001 250000 10000 100000" "0.00025 250000 10000 50000"; do
        read lr eps tu buf <<< "$c"
        tag=lr${lr}_eps${eps}_tu${tu}_buf${buf}
        $PY -m src.dqn.main train --seed $s --threads 3 --total_steps 500000 --out results/dqn/tuning --tag $tag \
            --lr $lr --eps_decay_steps $eps --target_update_every $tu --buffer_size $buf > logs/tune_dqn_${tag}_$s.log 2>&1 &
    done
    wait
fi

if [ "$MODE" = sarsa ]; then
    for c in "bytes 0.01 100000 0.95" "bytes 0.1 250000 0.99" "bits 0.01 100000 0.99" "bits 0.1 250000 0.95" \
             "deltas 0.01 250000 0.95" "deltas 0.1 100000 0.99" "bytes 0.01 250000 0.99" "bytes 0.1 100000 0.95"; do
        read f lr eps g <<< "$c"
        for s in 0 1; do
            $PY -m src.sarsa.main train --seed $s --total_steps 500000 --out results/sarsa/tuning \
                --features $f --lr $lr --eps_decay_steps $eps --gamma $g > logs/tune_sarsa_${f}_${lr}_${eps}_${g}_$s.log 2>&1 &
        done
    done
    wait
    $PY -m src.analysis select results/sarsa/tuning results/sarsa/best_config.json | tee logs/sarsa_select.log
    read f lr eps g < <($PY -c "import json; c=json.load(open('results/sarsa/best_config.json'))['config']; print(c['features'], c['lr'], c['eps_decay_steps'], c['gamma'])")
    for s in 0 1 2 3 4; do
        ($PY -m src.sarsa.main train --features $f --lr $lr --eps_decay_steps $eps --gamma $g --seed $s > logs/sarsa_seed$s.log 2>&1
         name=$($PY -c "from src.sarsa.main import Config; print(Config(features='$f', lr=$lr, eps_decay_steps=$eps, gamma=$g, seed=$s).name)")
         for ckpt in final best; do $PY -m src.sarsa.main test checkpoints/sarsa/${name}_$ckpt.npz; done
         $PY -m src.sarsa.main test checkpoints/sarsa/${name}_final.npz --sticky 0) >> logs/sarsa_test.log 2>&1 &
    done
    wait
fi

if [ "$MODE" = py ]; then
    $PY "$@"
fi
