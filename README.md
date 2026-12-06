See report at [AI2210_proj_RL_in_assault_game_Group_ZIN.pdf](https://github.com/1Light/zin/blob/main/AI2210_proj_RL_in_assault_game_Group_ZIN.pdf).

# Deep RL on Atari Assault

Linear SARSA on RAM, DQN / Double DQN on pixels and PPO on pixels, trained from scratch on `ALE/Assault-v5`
under a fixed budget of 2M agent steps, following the approved project proposal.

## Setup

```bash
uv sync
```

or `pip install -r requirements.txt` (`pyproject.toml` pins Python 3.14). On GPU nodes whose NVIDIA driver is older than CUDA 13 (our cluster: 12.8),
install the CUDA 12.8 build of the same torch version:

```bash
uv pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
```

All commands below run from the repository root.

## Evaluation protocol (shared)

| Role | Seeds | Use |
|---|---|---|
| Training | 0–4 (agent init + environment) | learning |
| Validation | env seeds 1000–1009, 10 episodes every 100k steps | tuning, checkpoint selection |
| Test | env seeds 9000–9029, 30 episodes per agent | reported once |

Sticky actions 0.25, frame skip 4, 108k-frame episode cap, ε = 0.01 at evaluation for value-based agents.

## SARSA and DQN / Double DQN

Code: `src/sarsa/main.py` (M1, linear SARSA), `src/dqn/main.py` (M2 + Double DQN + ablation switches), `src/analysis.py` (tables and figures).
Report: [`results/q_learning/ANALYSIS.md`](results/q_learning/ANALYSIS.md). Experiment log: `results/q_learning/runs.csv`.

Single runs:

```bash
python -m src.dqn.main train --seed 0                    # DQN
python -m src.dqn.main train --seed 0 --double           # Double DQN
python -m src.dqn.main train --seed 0 --tag notarget --target_update_every 1
python -m src.dqn.main train --seed 0 --tag lifeloss --life_loss_terminal
python -m src.dqn.main train --seed 0 --tag ram --ram    # MLP DQN on RAM
python -m src.sarsa.main train --seed 0 --features bytes --lr 0.01 --eps_decay_steps 250000 --gamma 0.99
```

Every option of the `Config` dataclass is a flag (`--lr`, `--total_steps`, …). Each run writes
`results/<model>/<run>/config.json` (with git commit) and `train.json` (episode returns, loss, mean Q, validation curve),
and saves `checkpoints/<model>/<run>_{best,final}.pt|.npz`.

Evaluate and inspect a checkpoint:

```bash
python -m src.dqn.main test checkpoints/dqn/ddqn_seed0_final.pt              # 30 test episodes -> test_final.json
python -m src.dqn.main test checkpoints/dqn/ddqn_seed0_final.pt --sticky 0   # sticky-action ablation
python -m src.dqn.main watch checkpoints/dqn/ddqn_seed0_final.pt --seed 9000 --video episode.gif
python -m src.sarsa.main inspect checkpoints/sarsa/<run>_final.npz            # largest RAM weights
```

Reproduce everything on SLURM (one GPU per job, 5 runs share a GPU):

```bash
sbatch -J q_sarsa  scripts/q_learning/run.sbatch sarsa                       # 8-config tuning + 5 final seeds
sbatch -J q_tune0  scripts/q_learning/run.sbatch dqn-tune 0                  # DQN tuning, seed 0
sbatch -J q_tune1  scripts/q_learning/run.sbatch dqn-tune 1                  # DQN tuning, seed 1
python -m src.analysis select results/dqn/tuning results/dqn/best_config.json   # -> default config wins
sbatch -J q_dqn      scripts/q_learning/run.sbatch dqn "0 1 2 3 4"
sbatch -J q_ddqn     scripts/q_learning/run.sbatch dqn "0 1 2 3 4" --double
sbatch -J q_notarget scripts/q_learning/run.sbatch dqn "0 1 2" --tag notarget --target_update_every 1
sbatch -J q_lifeloss scripts/q_learning/run.sbatch dqn "0 1 2" --tag lifeloss --life_loss_terminal
sbatch -J q_ram      scripts/q_learning/run.sbatch dqn "0 1 2" --tag ram --ram
python -m src.analysis                                                           # summary.json, runs.csv, figures
python -m src.report_figures                                                     # report figures (PDF + PNG) in results/q_learning/report_figures
```

Tuning selected the default `Config` (lr 1e-4, ε decay 250k, target period 10k, replay 100k), so the main runs use no
extra flags. If a re-run of the sweep selects another config, pass its flags (from `results/dqn/best_config.json`)
together with a `--tag` to the main and ablation jobs.
The `sbatch` script expects a packed environment at `$VENV_TAR` (default `~/zin-venv.tar.zst`).

## PPO

Code: `src/ppo/` (actor-critic model, rollout collection, GAE, PPO loss, network updates, training and evaluation).
Experiment scripts: `scripts/ppo/`. Results: `results/ppo/`.

### Hyperparameter tuning

Eight configurations are evaluated using two training seeds (42 and 43), with 500k agent steps per run.

| Hyperparameter | Search space | Selected |
|---|---|---|
| Learning rate | 0.0001, 0.00025 | 0.00025 |
| Clip range | 0.1, 0.2 | 0.2 |
| Entropy coefficient | 0.01, 0.02 | 0.02 |

The remaining settings are fixed: discount factor 0.99, GAE lambda 0.95, rollout length 2048, minibatch size 256, 4 epochs per rollout, value coefficient 0.5 and gradient-norm clipping 0.5.

### Training and evaluation

Five independent agents are trained from scratch using seeds 100–104 for 2M agent steps each. Validation is performed every 100k steps using seeds 1000–1009.

The best checkpoint of each agent is selected by mean validation score and evaluated greedily on 30 held-out test seeds (9000–9029).

### Ablation studies

| Experiment | Frame stack | Reward clipping |
|---|---|---|
| Baseline | 4 | Enabled |
| No frame stacking | 1 | Enabled |
| No reward clipping | 4 | Disabled |

Each ablation uses the baseline hyperparameters, the same five training seeds and the same 2M-step training budget.

### Results and checkpoints

- `results/ppo/validation/`: tuning results, selected hyperparameters and validation histories.
- `results/ppo/testing/`: held-out test results.
- `results/ppo/figures/`: learning curves and test score plots.
- `results/ppo/ablations/`: ablation results and comparative analysis.
- `results/ppo/error_analysis/`: error analysis results and figures.

## GRU sequence modeling

Code: `src/gru/` (action sequence dataset and GRU model).
Experiment scripts: `scripts/gru/`. Results: `results/gru/`.

The GRU learns to predict the next action of a trained PPO agent given its previous 32 actions.

### Data generation

Gameplay action sequences are collected using greedy action selection from the best validation checkpoint of PPO training seed 104 (`checkpoints/ppo/final/best_seed_104.pt`).

| Split | Environment seeds | Episodes |
|---|---|---:|
| Training | 2000–2199 | 200 |
| Validation | 3000–3049 | 50 |
| Testing | 4000–4049 | 50 |

Training examples are constructed using sliding windows of 32 consecutive actions, with the following action as the target. Windows never cross episode boundaries.

### Model and training configuration

| Parameter | Value |
|---|---:|
| Number of actions | 7 |
| Sequence length | 32 |
| Embedding dimension | 16 |
| GRU hidden size | 128 |
| GRU layers | 1 |
| Batch size | 256 |
| Learning rate | 0.001 |
| Maximum epochs | 20 |
| Early stopping patience | 5 |
| Training seed | 42 |
| Optimizer | Adam |
| Loss | Cross-entropy |

The best checkpoint is selected based on validation accuracy.

### Evaluation

The GRU is compared against a most-frequent-action baseline, which always predicts the most common target action in the training dataset.

Evaluation on held-out test episodes includes accuracy, macro-F1, per-action F1 and confusion matrices.

### Results and checkpoints

- `results/gru/data/`: training, validation and test action sequences.
- `results/gru/training/`: training history and validation metrics.
- `results/gru/testing/`: test metrics, baseline comparison and confusion matrix.
- `checkpoints/gru/`: best and latest model checkpoints.