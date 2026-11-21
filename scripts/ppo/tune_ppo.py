import itertools
import json
from pathlib import Path

from src.common.logging import setup_logging
from src.ppo.train import train_ppo


def main():
    # Create a timestamped log for this execution.
    logger = setup_logging(
        algorithm="ppo",
        experiment="tuning",
        output_dir="results/ppo/training",
    )

    learning_rates = [0.0001, 0.00025]  # hyp 1
    clip_ranges = [0.1, 0.2]  # hyp 2
    entropy_coefs = [0.01, 0.02]  # hyp 3
    seeds = [42, 43]

    results_dir = Path("results/ppo/validation")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load previous results in case a run was interrupted.
    results_file = results_dir / "ppo_tuning.json"

    if results_file.exists():
        with open(results_file) as file:
            all_results = json.load(file)
    else:
        all_results = []

    best_config = None
    best_score = float("-inf")

    configurations = itertools.product(
        learning_rates,
        clip_ranges,
        entropy_coefs,
    )

    for learning_rate, clip_range, entropy_coef in configurations:
        scores = []

        for seed in seeds:

            # Skip completed runs in case a run was interrupted.
            completed = next(
                (
                    result for result in all_results
                    if result["learning_rate"] == learning_rate
                    and result["clip_range"] == clip_range
                    and result["entropy_coef"] == entropy_coef
                    and result["seed"] == seed
                ),
                None,
            )

            if completed is not None:
                logger.info(
                    "Skipping completed run: seed=%s", seed
                )
                scores.append(
                    completed["validation_results"]["500000"]
                )
                continue

            logger.info(
                "Training: lr=%s, clip=%s, entropy=%s, seed=%s",
                learning_rate,
                clip_range,
                entropy_coef,
                seed,
            )

            model, validation_results = train_ppo(
                total_steps=500_000,
                seed=seed,
                learning_rate=learning_rate,
                clip_range=clip_range,
                entropy_coef=entropy_coef,
                validation_interval=250_000,
                logger=logger,
            )

            scores.append(validation_results[500_000])

            # Record each completed run.
            all_results.append({
                "learning_rate": learning_rate,
                "clip_range": clip_range,
                "entropy_coef": entropy_coef,
                "seed": seed,
                "validation_results": validation_results,
            })

            with open(results_file, "w") as file:
                json.dump(all_results, file, indent=2)

            logger.info(
                "Completed run: lr=%s, clip=%s, entropy=%s, "
                "seed=%s, validation score=%.2f",
                learning_rate,
                clip_range,
                entropy_coef,
                seed,
                validation_results[500_000],
            )

            del model

        # Compare configurations using the average of both seeds.
        mean_score = sum(scores) / len(scores)

        logger.info(
            "Configuration: lr=%s, clip=%s, entropy=%s | "
            "Mean validation score: %.2f",
            learning_rate,
            clip_range,
            entropy_coef,
            mean_score,
        )

        if mean_score > best_score:
            best_score = mean_score
            best_config = {
                "learning_rate": learning_rate,
                "clip_range": clip_range,
                "entropy_coef": entropy_coef,
            }

    # Save the winning hyperparameters.
    with open(results_dir / "ppo_best_config.json", "w") as file:
        json.dump(best_config, file, indent=2)

    logger.info("Best PPO configuration: %s", best_config)
    logger.info("Mean validation score: %.2f", best_score)


if __name__ == "__main__":
    main()