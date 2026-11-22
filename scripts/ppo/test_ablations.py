import hashlib
import json
from pathlib import Path

import torch

from src.common.logging import setup_logging
from src.ppo.model import ActorCritic
from src.ppo.evaluate import evaluate_ppo


def main():
    experiments = [
        {
            "name": "no_frame_stacking",
            "stack_size": 1,
        },
        {
            "name": "no_reward_clipping",
            "stack_size": 4,
        },
    ]

    seeds = [100, 101, 102, 103, 104]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for experiment in experiments:
        name = experiment["name"]
        stack_size = experiment["stack_size"]

        results_dir = Path("results/ppo/ablations") / name
        validation_dir = results_dir / "validation"
        testing_dir = results_dir / "testing"

        checkpoint_dir = (
            Path("checkpoints/ppo/ablations") / name
        )

        testing_dir.mkdir(parents=True, exist_ok=True)

        # Create a separate timestamped log for each ablation.
        logger = setup_logging(
            algorithm="ppo",
            experiment=f"{name}_testing",
            output_dir=testing_dir,
        )

        logger.info("Testing ablation: %s", name)
        logger.info("Frame stack: %s", stack_size)

        # Verify that all five ablation models have finished training.
        for seed in seeds:
            validation_file = (
                validation_dir / f"ppo_{name}_seed_{seed}.json"
            )

            if not validation_file.exists():
                raise RuntimeError(
                    f"Ablation training is incomplete: "
                    f"{name}, seed {seed}."
                )

            with open(validation_file) as file:
                validation_results = json.load(file)

            if "2000000" not in validation_results:
                raise RuntimeError(
                    f"Ablation {name}, seed {seed} "
                    "has not completed 2 million training steps."
                )

        # Load previously completed test episodes.
        progress_file = testing_dir / "ppo_test_progress.json"

        if progress_file.exists():
            with open(progress_file) as file:
                progress = json.load(file)
        else:
            progress = {}

        all_results = {}

        for seed in seeds:
            checkpoint_path = (
                checkpoint_dir / f"best_seed_{seed}.pt"
            )

            if not checkpoint_path.exists():
                raise RuntimeError(
                    f"Missing checkpoint: {checkpoint_path}"
                )

            # Identify the exact checkpoint being evaluated.
            checkpoint_hash = hashlib.sha256(
                checkpoint_path.read_bytes()
            ).hexdigest()

            checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True,
            )

            checkpoint_step = checkpoint["steps_completed"]
            seed_key = str(seed)

            # Create the correct model architecture.
            model = ActorCritic(
                input_channels=stack_size
            ).to(device)

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            # Initialize testing progress for this model.
            if seed_key not in progress:
                progress[seed_key] = {
                    "checkpoint_step": checkpoint_step,
                    "checkpoint_hash": checkpoint_hash,
                    "episodes": {},
                }

            # Prevent mixing test results from different checkpoints.
            if (
                progress[seed_key]["checkpoint_step"] != checkpoint_step
                or progress[seed_key].get("checkpoint_hash")
                != checkpoint_hash
            ):
                raise RuntimeError(
                    f"Checkpoint changed for {name}, seed {seed}. "
                    "Existing test results cannot be reused."
                )

            logger.info(
                "Testing %s | Training seed: %s | "
                "Checkpoint step: %s",
                name,
                seed,
                checkpoint_step,
            )

            # Evaluate the same 30 held-out seeds as original PPO.
            for test_seed in range(9000, 9030):
                test_key = str(test_seed)

                if test_key in progress[seed_key]["episodes"]:
                    logger.info(
                        "Skipping completed episode: %s/%s",
                        seed,
                        test_seed,
                    )
                    continue

                _, scores = evaluate_ppo(
                    model,
                    seeds=[test_seed],
                    device=device,
                    stack_size=stack_size,
                )

                score = scores[0]
                progress[seed_key]["episodes"][test_key] = score

                logger.info(
                    "Test episode completed | Ablation: %s | "
                    "Training seed: %s | "
                    "Environment seed: %s | Score: %.2f",
                    name,
                    seed,
                    test_seed,
                    score,
                )

                # Save progress after every completed episode.
                temporary_file = progress_file.with_suffix(".tmp")

                with open(temporary_file, "w") as file:
                    json.dump(progress, file, indent=2)

                temporary_file.replace(progress_file)

            # Collect the 30 scores in the correct order.
            scores = [
                progress[seed_key]["episodes"][str(test_seed)]
                for test_seed in range(9000, 9030)
            ]

            mean_score = sum(scores) / len(scores)

            all_results[seed_key] = {
                "mean_score": mean_score,
                "scores": scores,
                "checkpoint_step": checkpoint_step,
                "checkpoint_hash": checkpoint_hash,
            }

            logger.info(
                "Ablation: %s | Seed: %s | Mean test score: %.2f",
                name,
                seed,
                mean_score,
            )

            del model

        # Save the complete results for all five models.
        results_file = testing_dir / "ppo_test_results.json"

        with open(results_file, "w") as file:
            json.dump(all_results, file, indent=2)

        logger.info("Completed testing ablation: %s", name)

    logger.info("All PPO ablation testing completed!")


if __name__ == "__main__":
    main()