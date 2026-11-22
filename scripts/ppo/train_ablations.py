import json
from pathlib import Path

from src.common.logging import setup_logging
from src.ppo.train import train_ppo


def main():
    # Load the hyperparameters selected during PPO tuning.
    config_file = Path(
        "results/ppo/validation/ppo_best_config.json"
    )

    if not config_file.exists():
        raise RuntimeError(
            "PPO tuning is incomplete. Run scripts.ppo.tune_ppo first."
        )

    with open(config_file) as file:
        best_config = json.load(file)

    # Verify that the original five PPO models have finished training.
    baseline_dir = Path("results/ppo/validation")

    for seed in [100, 101, 102, 103, 104]:
        baseline_file = baseline_dir / f"ppo_final_seed_{seed}.json"

        if not baseline_file.exists():
            raise RuntimeError(
                f"Original PPO training is incomplete for seed {seed}."
            )

        with open(baseline_file) as file:
            baseline_results = json.load(file)

        if "2000000" not in baseline_results:
            raise RuntimeError(
                f"Original PPO seed {seed} has not completed 2M steps."
            )

    # Each experiment changes exactly one PPO component.
    experiments = [
        {
            "name": "no_frame_stacking",
            "stage": "ablation_no_frame_stacking",
            "stack_size": 1,
            "clip_rewards": True,
        },
        {
            "name": "no_reward_clipping",
            "stage": "ablation_no_reward_clipping",
            "stack_size": 4,
            "clip_rewards": False,
        },
    ]

    seeds = [100, 101, 102, 103, 104]

    for experiment in experiments:
        name = experiment["name"]
        results_dir = Path("results/ppo/ablations") / name
        training_dir = results_dir / "training"
        validation_dir = results_dir / "validation"

        training_dir.mkdir(parents=True, exist_ok=True)
        validation_dir.mkdir(parents=True, exist_ok=True)

        # Create a timestamped log for this ablation.
        logger = setup_logging(
            algorithm="ppo",
            experiment=name,
            output_dir=training_dir,
        )

        logger.info("Starting ablation: %s", name)
        logger.info("Hyperparameters: %s", best_config)
        logger.info(
            "Frame stack: %s | Reward clipping: %s",
            experiment["stack_size"],
            experiment["clip_rewards"],
        )

        for seed in seeds:
            output_file = (
                validation_dir / f"ppo_{name}_seed_{seed}.json"
            )

            # Skip models that have already completed training.
            if output_file.exists():
                with open(output_file) as file:
                    previous_results = json.load(file)

                if "2000000" in previous_results:
                    logger.info(
                        "Skipping completed ablation: %s | Seed: %s",
                        name,
                        seed,
                    )
                    continue

            logger.info(
                "Training ablation: %s | Seed: %s",
                name,
                seed,
            )

            model, validation_results = train_ppo(
                total_steps=2_000_000,
                seed=seed,
                learning_rate=best_config["learning_rate"],
                clip_range=best_config["clip_range"],
                entropy_coef=best_config["entropy_coef"],
                validation_interval=100_000,
                logger=logger,
                stage=experiment["stage"],
                stack_size=experiment["stack_size"],
                clip_rewards=experiment["clip_rewards"],
            )

            # Save all 20 validation scores for this model.
            with open(output_file, "w") as file:
                json.dump(validation_results, file, indent=2)

            logger.info(
                "Completed ablation: %s | Seed: %s",
                name,
                seed,
            )

            del model

        logger.info("Completed all five seeds for %s", name)

    logger.info("All PPO ablation training runs completed!")


if __name__ == "__main__":
    main()