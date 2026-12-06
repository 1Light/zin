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

_To be filled in by the PPO owner (`scripts/ppo/`, `src/ppo/`, `results/ppo/`)._

## GRU sequence generation

_To be filled in by the GRU owner (`scripts/gru/`, `src/gru/`, `results/gru/`)._
