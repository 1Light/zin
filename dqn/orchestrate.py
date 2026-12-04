import argparse
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import torch
from dqn.train import training
from dqn.evaluate import evaluate
from dqn.model import make_qnet

def load_qnet(checkpoint_path, device):
    """Rebuild the network for this experiment's input and fill it with saved weights."""
    qnet = make_qnet(frame_stack=args.frame_stack, obs_type=args.obs_type, dueling=args.dueling).to(device)
    qnet.load_state_dict(torch.load(checkpoint_path, map_location=device))
    qnet.eval()
    return qnet

def score(qnet, seeds):
    """Mean return of a frozen agent over one episode per environment seed."""
    return float(np.mean([evaluate(device=device, seed=s, qnet=qnet,
                                   frame_stack=args.frame_stack, obs_type=args.obs_type)
                          for s in range(*seeds)]))

def config_name(config):
    return "_".join(f"{k}={v}" for k, v in config.items())

def train_or_skip(run_dir, budget, **kwargs):
    """Train one run; with --resume, skip it if it already finished.

    A run is finished once its last checkpoint is on disk (training() saves it atomically).
    A run cut off by the time limit is restarted from scratch: its stale checkpoints are
    removed first, and training() rewrites config.json and train_log.csv.
    """
    if (run_dir / f"qnet_step{budget}.pt").exists():
        print(f"resume: {run_dir} already finished, skipping", flush=True)
        return
    for stale in run_dir.glob("qnet_step*.pt*"):
        stale.unlink()
    training(device=device, run_dir=run_dir, max_train_budget=budget, **kwargs)

def check_resume_settings():
    """Refuse to resume an experiment that was started with different settings."""
    if exp_file.exists():
        saved = json.loads(exp_file.read_text())
        if saved != json.loads(json.dumps(experiment)):
            diff = {k: (saved.get(k), v) for k, v in json.loads(json.dumps(experiment)).items() if saved.get(k) != v}
            raise SystemExit(f"{exp_dir} was started with different settings (saved, now): {diff}")
        return
    # started before experiment.json existed: compare against every run's config.json
    # (keys missing in older configs take the default the code had before they were added)
    defaults = dict(terminal_on_life_loss=False, frame_stack=4, obs_type="pixels",
                    reward_clipping=True, reward_scale=0.01, dueling=False)
    for cfg_file in sorted(exp_dir.glob("*/**/config.json")):
        cfg = json.loads(cfg_file.read_text())
        stage = cfg_file.relative_to(exp_dir).parts[0]
        expected = dict(ablation, max_train_budget=tuning_budget if stage == "tuning" else final_budget)
        diff = {k: (cfg.get(k, defaults.get(k)), v) for k, v in expected.items()
                if cfg.get(k, defaults.get(k)) != v}
        if diff:
            raise SystemExit(f"{cfg_file} was trained with different settings (saved, now): {diff}")

training_seeds = [0, 5]        # range() excludes the end: seeds 0-4
tuning_seeds = [0, 2]          # seeds 0-1
validation_seeds = [1000, 1010]  # seeds 1000-1009
test_seeds = [9000, 9030]        # seeds 9000-9029

# experiment name -> runs/<name>/{experiment.json,tuning,tuning_scores.json,final,results.json}
parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="experiment name, e.g. dqn_bs_lr_grid")
parser.add_argument("--resume", action="store_true",
                    help="continue runs/<name> after a job was killed (e.g. by the time limit): "
                         "finished tuning runs and final seeds are kept, unfinished ones are rerun")
parser.add_argument("--gpu", type=int, default=0,
                    help="which of the job's allocated GPUs to use (0, 1, ...); does not affect results")
# experiment settings (model + ablations), not hyperparameters: fixed for the whole experiment
# (tuning + final runs)
parser.add_argument("--dueling", action="store_true",
                    help="dueling Q-network: value and advantage streams, Q = V + A - mean(A)")
parser.add_argument("--terminal-on-life-loss", action="store_true",
                    help="treat life loss as terminal in training targets (evaluation always plays full games)")
parser.add_argument("--frame-stack", type=int, default=4,
                    help="number of stacked observations; the frame-stack ablation uses 1")
parser.add_argument("--obs-type", choices=["pixels", "ram"], default="pixels",
                    help="pixels: 84x84 grayscale frames + CNN; ram: 128 RAM bytes + MLP")
parser.add_argument("--no-reward-clipping", dest="reward_clipping", action="store_false",
                    help="learn from the raw game score times --reward-scale instead of sign(reward) "
                         "(evaluation always reports the raw score)")
parser.add_argument("--reward-scale", type=float, default=0.01,
                    help="multiplier on the raw score when reward clipping is off")
# training budgets in agent steps; keep the defaults for reported experiments (small values are for smoke tests)
parser.add_argument("--tuning-budget", type=int, default=250_000, help="steps per tuning run (25%% of the full budget)")
parser.add_argument("--final-budget", type=int, default=1_000_000, help="steps per final run")
args = parser.parse_args()
if args.frame_stack < 1:
    parser.error("--frame-stack must be >= 1")
if torch.cuda.is_available():
    if not 0 <= args.gpu < torch.cuda.device_count():
        parser.error(f"--gpu {args.gpu}: this job has {torch.cuda.device_count()} GPU(s)")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)  # so nothing lands on GPU 0 by default
else:
    device = torch.device("cpu")
print(f"device: {device}", flush=True)
tuning_budget, final_budget = args.tuning_budget, args.final_budget
ablation = dict(terminal_on_life_loss=args.terminal_on_life_loss, frame_stack=args.frame_stack,
                obs_type=args.obs_type, reward_clipping=args.reward_clipping,
                reward_scale=args.reward_scale, dueling=args.dueling)

# grid search: add a key or a value here to search more; the loop stays the same
search_space = {
    "batch_size": [128, 32],
    "learning_rate": [1e-4, 2.5e-4],
}
configs = [dict(zip(search_space, values)) for values in itertools.product(*search_space.values())]

# everything that defines the experiment; a resumed experiment must match it exactly
experiment = dict(**ablation, search_space=search_space, tuning_budget=tuning_budget,
                  final_budget=final_budget, training_seeds=training_seeds, tuning_seeds=tuning_seeds,
                  validation_seeds=validation_seeds, test_seeds=test_seeds)
exp_dir = Path("runs") / args.name
exp_file = exp_dir / "experiment.json"
if exp_dir.exists():
    if not args.resume:
        raise SystemExit(f"{exp_dir} already exists; choose another --name to avoid overwriting results, "
                         f"or pass --resume to continue it")
    if (exp_dir / "results.json").exists():
        print(f"{exp_dir} is already complete (results.json exists); nothing to resume")
        sys.exit(0)
    check_resume_settings()
    print(f"resuming {exp_dir}", flush=True)
exp_dir.mkdir(parents=True, exist_ok=True)
with open(exp_file, "w") as f:
    json.dump(experiment, f, indent=2)

# loop over all hyperparameter
for config, seed in itertools.product(configs, range(*tuning_seeds)):
    train_or_skip(
        exp_dir / "tuning" / config_name(config) / f"seed{seed}",
        tuning_budget,
        seed=seed,
        checkpoint_every=tuning_budget,  # save only the final model; tuning scores the end of each run
        **ablation,
        **config
    )

# validation and hyperparameter selection
# score of a config = mean validation score of its agents (one per tuning seed).
# The selection is saved: validation episodes use unseeded exploration noise, so scoring again
# after a restart could pick a different config than the one the final runs already use.
tuning_file = exp_dir / "tuning_scores.json"
if tuning_file.exists():
    saved = json.loads(tuning_file.read_text())
    tuning_scores, best_config = saved["tuning_scores"], saved["best_config"]
    print(f"resume: reusing saved hyperparameter selection from {tuning_file}")
else:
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

    # a job that predates tuning_scores.json may have started final runs already: keep their config
    final_configs = [json.loads(p.read_text()) for p in sorted(exp_dir.glob("final/seed*/config.json"))]
    if final_configs:
        chosen = [{k: cfg[k] for k in search_space} for cfg in final_configs]
        if any(c != chosen[0] for c in chosen):
            raise SystemExit(f"final runs in {exp_dir} use different hyperparameters: {chosen}")
        if chosen[0] != best_config:
            print(f"resume: re-scored validation prefers {best_config}, but the final runs were started "
                  f"with {chosen[0]}; keeping {chosen[0]}")
        best_config = chosen[0]
    with open(tuning_file, "w") as f:
        json.dump(dict(tuning_scores=tuning_scores, best_config=best_config), f, indent=2)
print(f"best config: {best_config}")

# fix hyperparameter
# start formal training
for seed in range(*training_seeds):
    train_or_skip(
        exp_dir / "final" / f"seed{seed}",
        final_budget,
        seed=seed,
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
