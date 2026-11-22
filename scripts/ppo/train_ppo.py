import json
from pathlib import Path

from src.common.logging import setup_logging
from src.ppo.train import train_ppo


def main():
    # Create a separate log file for this execution.
    logger = setup_logging(
        algorithm="ppo",
        experiment="final_training",
        output_dir="results/ppo/training",
    )

    # Verify that hyperparameter tuning is complete.
    results_dir = Path("results/ppo/validation")
    tuning_file = results_dir / "ppo_tuning.json"
    config_file = results_dir / "ppo_best_config.json"

    if not tuning_file.exists() or not config_file.exists():
        raise RuntimeError(
            "PPO tuning is incomplete. Run scripts.ppo.tune_ppo first."
        )

    with open(tuning_file) as file:
        tuning_results = json.load(file)

    completed_runs = {
        (
            result["learning_rate"],
            result["clip_range"],
            result["entropy_coef"],
            result["seed"],
        )
        for result in tuning_results
        if "500000" in result["validation_results"]
    }

    if len(completed_runs) != 16:
        raise RuntimeError(
            f"PPO tuning is incomplete: {len(completed_runs)}/16 runs completed."
        )

    # Load the winning hyperparameters.
    with open(config_file) as file:
        best_config = json.load(file)

    # Train five independent models.
    seeds = [100, 101, 102, 103, 104]

    for seed in seeds:
        output_file = results_dir / f"ppo_final_seed_{seed}.json"

        # Skip this seed if its training was already completed.
        if output_file.exists():
            with open(output_file) as file:
                previous_results = json.load(file)

            if "2000000" in previous_results:
                logger.info("Skipping completed training seed %s", seed)
                continue

        logger.info("Final PPO training | Seed: %s", seed)
        logger.info("Hyperparameters: %s", best_config)

        model, validation_results = train_ppo(
            total_steps=2_000_000,
            seed=seed,
            learning_rate=best_config["learning_rate"],
            clip_range=best_config["clip_range"],
            entropy_coef=best_config["entropy_coef"],
            validation_interval=100_000,
            logger=logger,
            stage="final",
        )

        # Save the validation history for this seed.
        output_file = results_dir / f"ppo_final_seed_{seed}.json"

        with open(output_file, "w") as file:
            json.dump(validation_results, file, indent=2)

        logger.info("Finished training seed %s", seed)
        del model

    logger.info("All five PPO training runs completed!")


if __name__ == "__main__":
    main()