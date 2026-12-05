#!/bin/bash
# Formal training of Dueling DQN: one job, 2 GPUs, four orchestrate processes in parallel,
# two per GPU (each process is pinned to one GPU with --gpu).
# Each run tunes batch_size x learning_rate on its own (8 short runs), then trains 5 seeds
# at the full budget and writes runs/<name>/results.json.
# DQN counterparts: runs/dqn_bs_lr_grid, runs/dqn_life_loss, runs/dqn_frame_stack1, runs/dqn_ram.
# Submit from the repo root: sbatch scripts/train_dueling.sh
# After a job hits the time limit, continue it: sbatch scripts/train_dueling.sh --resume
#SBATCH --job-name=dueling-dqn
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# replay buffers live on the GPU (~5.6 GB for 4x84x84 pixels, ~1.4 GB for 1 frame,
# <0.2 GB for RAM), so host memory only holds the env loops

source /nfs-stor/$USER/envs/dqn/bin/activate
cd /nfs-stor/$USER/projects/rl/assault_dqn
mkdir -p logs

# GPU 0: dueling DQN (as runs/dqn_bs_lr_grid) + dueling, pixels -> RAM (as runs/dqn_ram)
python -m dqn.orchestrate --gpu 0 --name dueling_dqn --dueling "$@" > logs/dueling_dqn-$SLURM_JOB_ID.log 2>&1 &
python -m dqn.orchestrate --gpu 0 --name dueling_dqn_ram --dueling --obs-type ram "$@" > logs/dueling_dqn_ram-$SLURM_JOB_ID.log 2>&1 &
# GPU 1: dueling, life loss terminal (as runs/dqn_life_loss) + dueling, frame stack 1 (as runs/dqn_frame_stack1)
python -m dqn.orchestrate --gpu 1 --name dueling_dqn_life_loss --dueling --terminal-on-life-loss "$@" > logs/dueling_dqn_life_loss-$SLURM_JOB_ID.log 2>&1 &
python -m dqn.orchestrate --gpu 1 --name dueling_dqn_frame_stack1 --dueling --frame-stack 1 "$@" > logs/dueling_dqn_frame_stack1-$SLURM_JOB_ID.log 2>&1 &
wait   # keep the job alive until all runs finish
