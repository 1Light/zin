import itertools
import json
from pathlib import Path
import numpy as np
import torch
from dqn.train import training
from dqn.evaluate import evaluate
from dqn.model import make_qnet

def load_qnet(checkpoint_path, device):
    """Rebuild the network for this experiment's input and fill it with saved weights."""
    qnet = make_qnet(frame_stack=frame_stack, obs_type=obs_type, dueling=dueling).to(device)
    qnet.load_state_dict(torch.load(checkpoint_path, map_location=device))
    qnet.eval()
    return qnet

def score(qnet, seeds):
    """Mean return of a frozen agent over one episode per environment seed."""
    return float(np.mean([evaluate(device=device, seed=s, qnet=qnet,
                                   frame_stack=frame_stack, obs_type=obs_type)
                          for s in range(*seeds)]))

def config_name(config):
    return "_".join(f"{k}={v}" for k, v in config.items())

training_seeds = [0, 5]        # range() excludes the end: seeds 0-4
tuning_seeds = [0, 2]          # seeds 0-1
validation_seeds = [1000, 1010]  # seeds 1000-1009
test_seeds = [9000, 9030]        # seeds 9000-9029
tuning_budget = 250_000          # 25% of the 1M budget
final_budget = 2_000_000         # main experiments (DQN / Double / Dueling); the ablations use 1_000_000

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# experiment name -> runs/<name>/{tuning,final,results.json}
name = "dqn_2m"
# experiment settings (model + ablations), not hyperparameters: fixed for the whole experiment
double = False                  # Double DQN target: the online network picks the next action, the target network values it
dueling = False                 # dueling Q-network: value and advantage streams, Q = V + A - mean(A)
terminal_on_life_loss = False   # treat life loss as terminal in training targets (evaluation always plays full games)
frame_stack = 4                 # number of stacked observations; the frame-stack ablation uses 1
obs_type = "pixels"             # pixels: 84x84 grayscale frames + CNN; ram: 128 RAM bytes + MLP
reward_clipping = True          # False: learn from the raw game score times reward_scale instead of sign(reward)
reward_scale = 0.01             # multiplier on the raw score when reward clipping is off
ablation = dict(terminal_on_life_loss=terminal_on_life_loss, frame_stack=frame_stack,
                obs_type=obs_type, reward_clipping=reward_clipping,
                reward_scale=reward_scale, dueling=dueling, double=double)

exp_dir = Path("runs") / name
if exp_dir.exists():
    raise SystemExit(f"{exp_dir} already exists; choose another name to avoid overwriting results")

# grid search: add a key or a value here to search more; the loop stays the same
search_space = {
    "batch_size": [128, 32],
    "learning_rate": [1e-4, 2.5e-4],
}
configs = [dict(zip(search_space, values)) for values in itertools.product(*search_space.values())]

# loop over all hyperparameter
for config, seed in itertools.product(configs, range(*tuning_seeds)):
    training(
        device=device,
        seed=seed,
        run_dir=exp_dir / "tuning" / config_name(config) / f"seed{seed}",
        max_train_budget=tuning_budget,
        checkpoint_every=tuning_budget,  # save only the final model; tuning scores the end of each run
        **ablation,
        **config
    )

# validation and hyperparameter selection
# score of a config = mean validation score of its agents (one per tuning seed)
tuning_scores = {}
for config in configs:
    agent_scores = [
        score(load_qnet(exp_dir / "tuning" / config_name(config) / f"seed{seed}" / f"qnet_step{tuning_budget}.pt", device),
              validation_seeds)
        for seed in range(*tuning_seeds)
    ]
    tuning_scores[config_name(config)] = float(np.mean(agent_scores))
    print(f"validation {config_name(config)}: {tuning_scores[config_name(config)]:.1f}")

best_config = max(configs, key=lambda c: tuning_scores[config_name(c)])
print(f"best config: {best_config}")

# fix hyperparameter
# start formal training
for seed in range(*training_seeds):
    training(
        device=device,
        seed=seed,
        run_dir=exp_dir / "final" / f"seed{seed}",
        max_train_budget=final_budget,
        **ablation,
        **best_config
    )

# loop over trained five agents: each plays every test seed once, using its last checkpoint
test_scores = [
    score(load_qnet(exp_dir / "final" / f"seed{seed}" / f"qnet_step{final_budget}.pt", device), test_seeds)
    for seed in range(*training_seeds)
]
print(f"test scores per agent: {test_scores}")
print(f"test mean: {np.mean(test_scores):.1f}")

with open(exp_dir / "results.json", "w") as f:
    json.dump(dict(**ablation,
                   tuning_scores=tuning_scores, best_config=best_config,
                   test_scores=test_scores, test_mean=float(np.mean(test_scores))), f, indent=2)
