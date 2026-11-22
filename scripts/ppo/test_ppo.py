import hashlib
import json
from pathlib import Path

import torch

from src.common.logging import setup_logging
from src.ppo.model import ActorCritic
from src.ppo.evaluate import evaluate_ppo


def save_progress(progress, progress_file):
    temporary_file = progress_file.with_suffix(".tmp")

    with open(temporary_file, "w") as file:
        json.dump(progress, file, indent=2)

    temporary_file.replace(progress_file)


def main():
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

    checkpoint_dir = Path("checkpoints/ppo/final")
    results_dir = Path("results/ppo/testing")
    results_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_results = {}

    progress_file = results_dir / "ppo_test_progress.json"

    if progress_file.exists():
        with open(progress_file) as file:
            progress = json.load(file)
    else:
        progress = {}

    for seed in [100, 101, 102, 103, 104]:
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

        checkpoint_hash = hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest()

        model = ActorCritic().to(device)
        model.load_state_dict(checkpoint["model_state_dict"])

        seed_key = str(seed)
        checkpoint_step = checkpoint["steps_completed"]

        if seed_key not in progress:
            progress[seed_key] = {
                "checkpoint_step": checkpoint_step,
                "checkpoint_hash": checkpoint_hash,
                "episodes": {},
                "episode_details": {},
            }

        if (
            progress[seed_key]["checkpoint_step"] != checkpoint_step
            or progress[seed_key].get("checkpoint_hash") != checkpoint_hash
        ):
            raise RuntimeError(
                f"Checkpoint changed for seed {seed}. "
                "Existing test results cannot be reused."
            )

        # Existing test runs may have scores but no detailed data.
        progress[seed_key].setdefault("episode_details", {})

        for test_seed in range(9000, 9030):
            test_key = str(test_seed)

            has_score = test_key in progress[seed_key]["episodes"]
            has_details = (
                test_key in progress[seed_key]["episode_details"]
            )

            if has_score and has_details:
                logger.info(
                    "Skipping completed episode: %s/%s",
                    seed,
                    test_seed,
                )
                continue

            _, scores, details = evaluate_ppo(
                model,
                seeds=[test_seed],
                device=device,
                collect_details=True,
            )

            new_score = scores[0]

            # Check consistency with scores from the original test run.
            if has_score:
                previous_score = progress[seed_key]["episodes"][test_key]

                if abs(previous_score - new_score) > 1e-5:
                    raise RuntimeError(
                        f"Score mismatch for training seed {seed}, "
                        f"environment seed {test_seed}: "
                        f"original={previous_score}, replay={new_score}"
                    )
            else:
                progress[seed_key]["episodes"][test_key] = new_score

            progress[seed_key]["episode_details"][test_key] = details[0]

            logger.info(
                "Test episode completed | Training seed: %s | "
                "Environment seed: %s | Score: %.2f | "
                "Length: %s | Terminated: %s | Truncated: %s",
                seed,
                test_seed,
                new_score,
                details[0]["episode_length"],
                details[0]["terminated"],
                details[0]["truncated"],
            )

            # Save after every completed episode.
            save_progress(progress, progress_file)

        scores = [
            progress[seed_key]["episodes"][str(test_seed)]
            for test_seed in range(9000, 9030)
        ]

        episode_details = [
            progress[seed_key]["episode_details"][str(test_seed)]
            for test_seed in range(9000, 9030)
        ]

        mean_score = sum(scores) / len(scores)

        all_results[seed_key] = {
            "mean_score": mean_score,
            "scores": scores,
            "episode_details": episode_details,
            "checkpoint_step": checkpoint_step,
            "checkpoint_hash": checkpoint_hash,
        }

        logger.info(
            "Seed %s | Mean test score: %.2f",
            seed,
            mean_score,
        )

        del model

    with open(results_dir / "ppo_test_results.json", "w") as file:
        json.dump(all_results, file, indent=2)

    logger.info("PPO testing and error-data collection completed!")


if __name__ == "__main__":
    main()