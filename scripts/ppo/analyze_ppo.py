import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.common.logging import setup_logging


def main():
    # Create a timestamped log for this analysis.
    logger = setup_logging(
        algorithm="ppo",
        experiment="analysis",
        output_dir="results/ppo/figures",
    )

    # Load the results from 150 test episodes.
    with open("results/ppo/testing/ppo_test_results.json") as file:
        results = json.load(file)

    seeds = sorted(results, key=int)
    mean_scores = [
        np.mean(results[seed]["scores"])
        for seed in seeds
    ]

    # Summarize performance across the five trained models.
    overall_mean = np.mean(mean_scores)
    overall_std = np.std(mean_scores, ddof=1)

    # Human-normalized score using published Assault reference scores.
    random_score = 222.4
    human_score = 742.0

    human_normalized_score = (
        (overall_mean - random_score) /
        (human_score - random_score)
    ) * 100

    # Hierarchical bootstrap: resample training seeds and their episodes.
    rng = np.random.default_rng(42)
    bootstrap_means = []

    for _ in range(10_000):
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        sampled_scores = []

        for seed in sampled_seeds:
            episode_scores = np.asarray(results[seed]["scores"])

            sampled_episodes = rng.choice(
                episode_scores,
                size=len(episode_scores),
                replace=True,
            )

            sampled_scores.extend(sampled_episodes)

        bootstrap_means.append(np.mean(sampled_scores))

    ci_lower, ci_upper = np.percentile(bootstrap_means, [2.5, 97.5])

    # Calculate IQM from the 150 test episode scores.
    all_scores = np.array([
        score
        for seed in seeds
        for score in results[seed]["scores"]
    ])

    sorted_scores = np.sort(all_scores)
    trim = len(sorted_scores) // 4
    iqm = np.mean(sorted_scores[trim:-trim])

    logger.info("Mean test score: %.2f", overall_mean)
    logger.info("Human-normalized score: %.2f%%", human_normalized_score)
    logger.info("95%% bootstrap CI: [%.2f, %.2f]", ci_lower, ci_upper)
    logger.info("Standard deviation across seeds: %.2f", overall_std)
    logger.info("Interquartile mean (IQM): %.2f", iqm)

    # Plot the mean test score for each training seed.
    output_dir = Path("results/ppo/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.bar(seeds, mean_scores)
    plt.xlabel("Training seed")
    plt.ylabel("Mean raw game score")
    plt.title("PPO performance on Assault")
    plt.tight_layout()
    plt.savefig(output_dir / "ppo_test_scores.png", dpi=200)
    plt.close()

    logger.info("Saved PPO test score figure.")

    # Plot validation learning curves for all five training seeds.
    validation_dir = Path("results/ppo/validation")
    histories = []
    steps = None

    for seed in [100, 101, 102, 103, 104]:
        with open(validation_dir / f"ppo_final_seed_{seed}.json") as file:
            history = json.load(file)

        seed_steps = sorted(int(step) for step in history)
        scores = [history[str(step)] for step in seed_steps]

        if steps is None:
            steps = seed_steps
        elif seed_steps != steps:
            raise ValueError(
                "Validation steps differ across training seeds."
            )

        histories.append(scores)
        plt.plot(seed_steps, scores, alpha=0.4, label=f"Seed {seed}")

    # Calculate the average validation score at each training step.
    mean_history = np.mean(histories, axis=0)

    # Calculate normalized AUC for each training seed.
    logger.info("Validation learning-curve AUC:")

    for seed, scores in zip([100, 101, 102, 103, 104], histories):
        auc = np.trapezoid(scores, x=steps)
        normalized_auc = auc / (steps[-1] - steps[0])

        logger.info("Seed %s: %.2f", seed, normalized_auc)

    plt.plot(
        steps,
        mean_history,
        linewidth=2.5,
        label="Mean across seeds",
    )

    plt.xlabel("Environment steps")
    plt.ylabel("Mean validation game score")
    plt.title("PPO validation learning curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "ppo_learning_curves.png", dpi=200)
    plt.close()

    logger.info("Saved PPO learning curves.")


if __name__ == "__main__":
    main()