from pathlib import Path

import torch

from src.common.environment import make_pixel_environment
from src.common.environment_state import (
    save_environment_state,
    restore_environment_state,
)
from src.ppo.model import ActorCritic
from src.ppo.rollout import collect_rollout
from src.ppo.gae import compute_gae
from src.ppo.update import update_ppo
from src.ppo.evaluate import evaluate_ppo


def train_ppo(
    total_steps=500_000,
    seed=42,
    learning_rate=0.0001,
    clip_range=0.2,
    entropy_coef=0.01,
    validation_interval=250_000,
    logger=None,
    stage="tuning",
):
    # Log to a file when a logger is provided; otherwise print normally.
    def report(message):
        if logger is not None:
            logger.info(message)
        else:
            print(message)

    # Set the random seed.
    torch.manual_seed(seed)

    # Create the environment and model.
    env = make_pixel_environment()
    observation, _ = env.reset(seed=seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Keep tuning checkpoints separate from final training checkpoints.
    if stage == "tuning":
        config_name = (
            f"lr_{learning_rate}_"
            f"clip_{clip_range}_"
            f"entropy_{entropy_coef}"
        )
        checkpoint_dir = Path("checkpoints/ppo/tuning") / config_name
    elif stage == "final":
        checkpoint_dir = Path("checkpoints/ppo/final")
    else:
        raise ValueError(f"Unknown PPO training stage: {stage}")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_score = float("-inf")
    validation_results = {}

    steps_completed = 0

    # Resume training if a recovery checkpoint exists.
    latest_checkpoint = checkpoint_dir / f"latest_seed_{seed}.pt"

    if latest_checkpoint.exists():
        checkpoint = torch.load(
            latest_checkpoint,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        steps_completed = checkpoint["steps_completed"]
        best_score = checkpoint["best_score"]
        validation_results = checkpoint["validation_results"]

        # Restore the ongoing Atari game.
        observation = restore_environment_state(
            env, checkpoint["environment_state"]
        )

        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())

        if device == "cuda" and checkpoint["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu())

        report(f"Resuming PPO from step {steps_completed}")

    while steps_completed < total_steps:
        # Stop the rollout exactly at the next validation step.
        next_validation = (
            (steps_completed // validation_interval) + 1
        ) * validation_interval

        num_steps = min(
            2048,
            total_steps - steps_completed,
            next_validation - steps_completed,
        )

        # Collect experiences using the current policy.
        rollout = collect_rollout(
            env,
            model,
            num_steps=num_steps,
            observation=observation,
            device=device,
        )

        # Continue the same game in the next rollout.
        observation = rollout["final_rollout_observation"]

        # Calculate advantages and estimated returns.
        advantages, returns = compute_gae(rollout)

        # Train the actor and critic.
        loss = update_ppo(
            model,
            optimizer,
            rollout,
            advantages,
            returns,
            device=device,
            clip_range=clip_range,
            entropy_coef=entropy_coef,
        )

        steps_completed += num_steps
        report(f"Steps: {steps_completed}/{total_steps} | Loss: {loss:.4f}")

        # Validate at the scheduled step.
        if steps_completed % validation_interval == 0:
            mean_score, scores = evaluate_ppo(
                model,
                seeds=range(1000, 1010),
                device=device,
            )

            report(
                f"Validation at {steps_completed} steps | "
                f"Mean score: {mean_score:.2f}"
            )

            validation_results[steps_completed] = mean_score

            # Save the model if validation performance improved.
            if mean_score > best_score:
                best_score = mean_score

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "steps_completed": steps_completed,
                        "seed": seed,
                        "validation_score": mean_score,
                    },
                    checkpoint_dir / f"best_seed_{seed}.pt",
                )

                report("New best checkpoint saved!")

            # Save the latest training progress for recovery.
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "steps_completed": steps_completed,
                    "seed": seed,
                    "best_score": best_score,
                    "validation_results": validation_results,
                    "environment_state": save_environment_state(
                        env, observation
                    ),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": (
                        torch.cuda.get_rng_state()
                        if device == "cuda"
                        else None
                    ),
                },
                latest_checkpoint,
            )

    env.close()
    return model, validation_results