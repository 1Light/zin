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
    stack_size=4,
    clip_rewards=True,
):
    # Log to a file when a logger is provided; otherwise print normally.
    def report(message):
        if logger is not None:
            logger.info(message)
        else:
            print(message)

    # Verify that the requested settings match the experiment.
    if stage == "ablation_no_frame_stacking":
        if stack_size != 1 or not clip_rewards:
            raise ValueError(
                "Frame-stacking ablation requires "
                "stack_size=1 and clip_rewards=True."
            )
    elif stage == "ablation_no_reward_clipping":
        if stack_size != 4 or clip_rewards:
            raise ValueError(
                "Reward-clipping ablation requires "
                "stack_size=4 and clip_rewards=False."
            )
    elif stage in ("tuning", "final"):
        if stack_size != 4 or not clip_rewards:
            raise ValueError(
                "Original PPO requires stack_size=4 "
                "and clip_rewards=True."
            )
    else:
        raise ValueError(f"Unknown PPO training stage: {stage}")

    # Set the random seed.
    torch.manual_seed(seed)

    # Create the environment and model.
    env = make_pixel_environment(stack_size=stack_size)
    observation, _ = env.reset(seed=seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ActorCritic(input_channels=stack_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Keep each experiment's checkpoints separate.
    if stage == "tuning":
        config_name = (
            f"lr_{learning_rate}_"
            f"clip_{clip_range}_"
            f"entropy_{entropy_coef}"
        )
        checkpoint_dir = Path("checkpoints/ppo/tuning") / config_name

    elif stage == "final":
        checkpoint_dir = Path("checkpoints/ppo/final")

    elif stage == "ablation_no_frame_stacking":
        checkpoint_dir = Path(
            "checkpoints/ppo/ablations/no_frame_stacking"
        )

    else:
        checkpoint_dir = Path(
            "checkpoints/ppo/ablations/no_reward_clipping"
        )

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
        advantages, returns = compute_gae(
            rollout,
            clip_rewards=clip_rewards,
        )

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
                stack_size=stack_size,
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