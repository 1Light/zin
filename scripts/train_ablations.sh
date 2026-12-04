#!/bin/bash
# Formal training of the representation ablations: one job, 2 GPUs, four orchestrate
# processes in parallel, two per GPU (each process is pinned to one GPU with --gpu).
# Each run tunes batch_size x learning_rate on its own (8 short runs), then trains 5 seeds
# at the full budget and writes runs/<name>/results.json. Baseline = runs/dqn_bs_lr_grid.
# Submit from the repo root: sbatch scripts/train_ablations.sh
# After a job hits the time limit, continue it: sbatch scripts/train_ablations.sh --resume
#SBATCH --job-name=dqn-ablations
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=cscc-gpu-p
#SBATCH --qos=cscc-gpu-qos
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# replay buffers live on the GPU (~5.6 GB for 4x84x84 pixels, ~2.8 GB for 2 frames, ~1.4 GB for 1,
# <0.2 GB for RAM), so host memory only holds the env loops

source /nfs-stor/$USER/envs/dqn/bin/activate
cd /nfs-stor/$USER/projects/rl/assault_dqn
mkdir -p logs

# GPU 0: reward clipping on -> off (raw score x 0.01) + pixels -> RAM (128 bytes x 4 stacked, MLP)
python -m dqn.orchestrate --gpu 0 --name dqn_no_reward_clip --no-reward-clipping "$@" > logs/dqn_no_reward_clip-$SLURM_JOB_ID.log 2>&1 &
python -m dqn.orchestrate --gpu 0 --name dqn_ram --obs-type ram "$@" > logs/dqn_ram-$SLURM_JOB_ID.log 2>&1 &
# GPU 1: frame stack 4 -> 1 + frame stack 4 -> 2 (completes the proposal's k in {1, 2, 4})
python -m dqn.orchestrate --gpu 1 --name dqn_frame_stack1 --frame-stack 1 "$@" > logs/dqn_frame_stack1-$SLURM_JOB_ID.log 2>&1 &
python -m dqn.orchestrate --gpu 1 --name dqn_frame_stack2 --frame-stack 2 "$@" > logs/dqn_frame_stack2-$SLURM_JOB_ID.log 2>&1 &
wait   # keep the job alive until all runs finish
