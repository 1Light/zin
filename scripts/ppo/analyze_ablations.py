import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.common.logging import setup_logging


SEEDS = [100, 101, 102, 103, 104]
TEST_SEEDS = range(9000, 9030)

RANDOM_SCORE = 222.4
HUMAN_SCORE = 742.0

BASE_DIR = Path("results/ppo")
OUTPUT_DIR = BASE_DIR / "ablations/comparison"

EXPERIMENTS = {
    "baseline": {
        "label": "Original PPO",
        "testing": BASE_DIR / "testing/ppo_test_results.json",
        "validation": BASE_DIR / "validation",
    },
    "no_frame_stacking": {
        "label": "No frame stacking",
        "testing": (
            BASE_DIR
            / "ablations/no_frame_stacking/testing/ppo_test_results.json"
        ),
        "validation": (
            BASE_DIR / "ablations/no_frame_stacking/validation"
        ),
    },
    "no_reward_clipping": {
        "label": "No reward clipping",
        "testing": (
            BASE_DIR
            / "ablations/no_reward_clipping/testing/ppo_test_results.json"
        ),
        "validation": (
            BASE_DIR / "ablations/no_reward_clipping/validation"
        ),
    },
}


def load_test_results(path):
    # Require complete results from all five trained models.
    with open(path) as file:
        results = json.load(file)

    scores = []

    for seed in SEEDS:
        seed_results = results[str(seed)]
        episode_scores = np.asarray(
            seed_results["scores"], dtype=float
        )

        if len(episode_scores) != len(TEST_SEEDS):
            raise ValueError(
                f"Expected 30 test scores for seed {seed} in {path}."
            )

        scores.append(episode_scores)

    # Shape: 5 trained models x 30 test episodes.
    return np.stack(scores)


def load_validation_results(directory, name):
    histories = []
    steps = None

    for seed in SEEDS:
        if name == "baseline":
            filename = f"ppo_final_seed_{seed}.json"
        else:
            filename = f"ppo_{name}_seed_{seed}.json"

        with open(directory / filename) as file:
            history = json.load(file)

        seed_steps = sorted(int(step) for step in history)
        seed_scores = [history[str(step)] for step in seed_steps]

        if steps is None:
            steps = seed_steps
        elif steps != seed_steps:
            raise ValueError(
                f"Validation steps differ for {name}, seed {seed}."
            )

        histories.append(seed_scores)

    if len(steps) != 20:
        raise ValueError(
            f"Expected 20 validation points for {name}."
        )

    # Shape: 5 trained models x 20 validation points.
    return np.asarray(steps), np.asarray(histories)


def calculate_metrics(scores, steps, histories):
    # Average the 30 episodes for each trained model.
    seed_means = np.mean(scores, axis=1)

    # Average performance across the five trained models.
    overall_mean = float(np.mean(seed_means))
    overall_std = float(np.std(seed_means, ddof=1))

    # Human-normalized score.
    hns = (
        (overall_mean - RANDOM_SCORE)
        / (HUMAN_SCORE - RANDOM_SCORE)
    ) * 100

    # Hierarchical bootstrap: sample models, then their episodes.
    rng = np.random.default_rng(42)
    bootstrap_means = []

    for _ in range(10_000):
        sampled_models = rng.choice(
            len(SEEDS), size=len(SEEDS), replace=True
        )

        sampled_scores = []

        for model_index in sampled_models:
            episodes = rng.choice(
                scores[model_index],
                size=len(TEST_SEEDS),
                replace=True,
            )
            sampled_scores.extend(episodes)

        bootstrap_means.append(np.mean(sampled_scores))

    ci_lower, ci_upper = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    # Match the IQM calculation in analyze_ppo.py.
    sorted_scores = np.sort(scores.flatten())
    trim = len(sorted_scores) // 4
    iqm = float(np.mean(sorted_scores[trim:-trim]))

    # Normalized learning-curve AUC for each trained model.
    auc_values = [
        float(
            np.trapezoid(history, x=steps)
            / (steps[-1] - steps[0])
        )
        for history in histories
    ]

    return {
        "mean_test_score": overall_mean,
        "standard_deviation": overall_std,
        "ci_95": [float(ci_lower), float(ci_upper)],
        "iqm": iqm,
        "human_normalized_score": float(hns),
        "normalized_auc_mean": float(np.mean(auc_values)),
        "normalized_auc_by_seed": {
            str(seed): auc
            for seed, auc in zip(SEEDS, auc_values)
        },
        "mean_test_score_by_seed": {
            str(seed): float(score)
            for seed, score in zip(SEEDS, seed_means)
        },
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(
        algorithm="ppo",
        experiment="ablation_analysis",
        output_dir=OUTPUT_DIR,
    )

    all_metrics = {}
    all_scores = {}
    all_histories = {}
    validation_steps = None

    # Analyze original PPO and both ablations.
    for name, experiment in EXPERIMENTS.items():
        scores = load_test_results(experiment["testing"])

        steps, histories = load_validation_results(
            experiment["validation"], name
        )

        if validation_steps is None:
            validation_steps = steps
        elif not np.array_equal(validation_steps, steps):
            raise ValueError(
                "Validation steps differ between experiments."
            )

        metrics = calculate_metrics(scores, steps, histories)

        all_scores[name] = scores
        all_histories[name] = histories
        all_metrics[name] = metrics

        logger.info("Experiment: %s", experiment["label"])
        logger.info(
            "Mean test score: %.2f", metrics["mean_test_score"]
        )
        logger.info(
            "Standard deviation: %.2f",
            metrics["standard_deviation"],
        )
        logger.info(
            "95%% CI: [%.2f, %.2f]", *metrics["ci_95"]
        )
        logger.info("IQM: %.2f", metrics["iqm"])
        logger.info(
            "Human-normalized score: %.2f%%",
            metrics["human_normalized_score"],
        )
        logger.info(
            "Mean normalized AUC: %.2f",
            metrics["normalized_auc_mean"],
        )

    baseline_means = np.mean(all_scores["baseline"], axis=1)

    # Compare both ablations against original PPO.
    for name in ["no_frame_stacking", "no_reward_clipping"]:
        ablation_means = np.mean(all_scores[name], axis=1)

        # Compare models trained with the same random seed.
        differences = ablation_means - baseline_means

        effect = float(np.mean(differences))

        all_metrics[name]["difference_from_baseline"] = effect
        all_metrics[name]["difference_by_seed"] = {
            str(seed): float(difference)
            for seed, difference in zip(SEEDS, differences)
        }

        logger.info(
            "%s | Change from original PPO: %+.2f points",
            EXPERIMENTS[name]["label"],
            effect,
        )

        for seed, difference in zip(SEEDS, differences):
            logger.info(
                "Seed %s | Score difference: %+.2f",
                seed,
                difference,
            )

    # Save metrics and paired comparisons as JSON.
    metrics_file = OUTPUT_DIR / "ppo_ablation_comparison.json"

    with open(metrics_file, "w") as file:
        json.dump(all_metrics, file, indent=2)

    logger.info("Saved metrics: %s", metrics_file)

    # Plot 1: Compare overall mean test scores.
    names = list(EXPERIMENTS)
    labels = [EXPERIMENTS[name]["label"] for name in names]
    means = [
        all_metrics[name]["mean_test_score"]
        for name in names
    ]

    plt.figure(figsize=(9, 5))
    plt.bar(labels, means)
    plt.ylabel("Mean raw game score")
    plt.title("PPO Ablation: Test Performance")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "ppo_ablation_test_scores.png",
        dpi=200,
    )
    plt.close()

    logger.info("Saved test performance comparison.")

    # Plot 2: Compare the average validation learning curves.
    plt.figure(figsize=(9, 5))

    for name, experiment in EXPERIMENTS.items():
        mean_history = np.mean(all_histories[name], axis=0)

        plt.plot(
            validation_steps,
            mean_history,
            label=experiment["label"],
        )

    plt.xlabel("Training steps")
    plt.ylabel("Mean validation game score")
    plt.title("PPO Ablation: Learning Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "ppo_ablation_learning_curves.png",
        dpi=200,
    )
    plt.close()

    logger.info("Saved learning curve comparison.")

    # Plot 3: Show the effect on every matching training seed.
    plt.figure(figsize=(9, 5))

    x = np.arange(len(SEEDS))
    width = 0.35

    for index, name in enumerate(
        ["no_frame_stacking", "no_reward_clipping"]
    ):
        differences = [
            all_metrics[name]["difference_by_seed"][str(seed)]
            for seed in SEEDS
        ]

        plt.bar(
            x + (index - 0.5) * width,
            differences,
            width,
            label=EXPERIMENTS[name]["label"],
        )

    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(x, SEEDS)
    plt.xlabel("Training seed")
    plt.ylabel("Change in mean test score")
    plt.title("PPO Ablation: Difference from Original PPO")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "ppo_ablation_seed_differences.png",
        dpi=200,
    )
    plt.close()

    logger.info("Saved matched-seed comparison.")
    logger.info("PPO ablation analysis completed!")


if __name__ == "__main__":
    main()