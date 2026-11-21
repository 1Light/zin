import hashlib
import json
from pathlib import Path

import torch

from src.common.logging import setup_logging
from src.ppo.model import ActorCritic
from src.ppo.evaluate import evaluate_ppo


def main():
    # Create a timestamped log for this execution.
    logger = setup_logging(
        algorithm="ppo",
        experiment="testing",
        output_dir="results/ppo/testing",
    )

    # Verify that final training is complete.
    validation_dir = Path("results/ppo/validation")
    config_file = validation_dir / "ppo_best_config.json"

    if not config_file.exists():
        raise RuntimeError(
            "PPO tuning is incomplete. Run scripts.ppo.tune_ppo first."
        )

    for seed in [100, 101, 102, 103, 104]:
        result_file = validation_dir / f"ppo_final_seed_{seed}.json"

        if not result_file.exists():
            raise RuntimeError(
                f"Final PPO training for seed {seed} is incomplete."
            )

        with open(result_file) as file:
            results = json.load(file)

        if "2000000" not in results:
            raise RuntimeError(
                f"Seed {seed} has not completed 2 million training steps."
            )

    # Load the winning hyperparameters.
    with open(config_file) as file:
        config = json.load(file)

    config_name = (
        f"lr_{config['learning_rate']}_"
        f"clip_{config['clip_range']}_"
        f"entropy_{config['entropy_coef']}"
    )

    checkpoint_dir = Path("checkpoints/ppo") / config_name
    results_dir = Path("results/ppo/testing")
    results_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    # Load previously completed test episodes.
    progress_file = results_dir / "ppo_test_progress.json"

    if progress_file.exists():
        with open(progress_file) as file:
            progress = json.load(file)
    else:
        progress = {}

    for seed in [100, 101, 102, 103, 104]:
        # Load the best validation checkpoint for this training seed.
        checkpoint_path = checkpoint_dir / f"best_seed_{seed}.pt"

        if not checkpoint_path.exists():
            raise RuntimeError(
                f"Missing best checkpoint for seed {seed}: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        # Identify the exact checkpoint file.
        checkpoint_hash = hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest()

        model = ActorCritic().to(device)
        model.load_state_dict(checkpoint["model_state_dict"])

        # Track completed episodes for this model.
        seed_key = str(seed)
        checkpoint_step = checkpoint["steps_completed"]

        if seed_key not in progress:
            progress[seed_key] = {
                "checkpoint_step": checkpoint_step,
                "checkpoint_hash": checkpoint_hash,
                "episodes": {},
            }

        # Prevent reusing results from a different checkpoint.
        if (
            progress[seed_key]["checkpoint_step"] != checkpoint_step
            or progress[seed_key].get("checkpoint_hash") != checkpoint_hash
        ):
            raise RuntimeError(
                f"Checkpoint changed for seed {seed}. "
                "Existing test results cannot be reused."
            )

        # Evaluate 30 held-out environment seeds.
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
            )

            progress[seed_key]["episodes"][test_key] = scores[0]

            # Log the completed episode.
            logger.info(
                "Test episode completed | Training seed: %s | "
                "Environment seed: %s | Score: %.2f",
                seed,
                test_seed,
                scores[0],
            )

            # Save after every completed episode.
            temporary_file = progress_file.with_suffix(".tmp")

            with open(temporary_file, "w") as file:
                json.dump(progress, file, indent=2)

            temporary_file.replace(progress_file)

        # Collect all 30 scores in the correct seed order.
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
            "Seed %s | Mean test score: %.2f",
            seed,
            mean_score,
        )

        del model

    # Save results from all five models.
    with open(results_dir / "ppo_test_results.json", "w") as file:
        json.dump(all_results, file, indent=2)

    logger.info("PPO testing completed!")


if __name__ == "__main__":
    main()