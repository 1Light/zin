import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.common.logging import setup_logging


SEEDS = [100, 101, 102, 103, 104]
TEST_SEEDS = range(9000, 9030)
ACTIONS = [
    "NOOP",
    "FIRE",
    "UP",
    "RIGHT",
    "LEFT",
    "RIGHTFIRE",
    "LEFTFIRE",
]
STAGES = ["beginning", "middle", "end"]

RESULTS_FILE = Path("results/ppo/testing/ppo_test_results.json")
OUTPUT_DIR = Path("results/ppo/error_analysis")


def load_episodes():
    with open(RESULTS_FILE) as file:
        results = json.load(file)

    episodes = []

    for seed in SEEDS:
        result = results[str(seed)]
        scores = result["scores"]
        details = result["episode_details"]

        if len(scores) != 30 or len(details) != 30:
            raise ValueError(f"Incomplete testing data for model {seed}")

        for test_seed, score, detail in zip(TEST_SEEDS, scores, details):
            if (
                detail["environment_seed"] != test_seed
                or detail["score"] != score
            ):
                raise ValueError(
                    f"Episode data mismatch: model {seed}, "
                    f"environment seed {test_seed}"
                )

            if sum(detail["action_counts"]) != detail["episode_length"]:
                raise ValueError(
                    f"Action counts do not match episode length: "
                    f"model {seed}, environment seed {test_seed}"
                )

            for action_id in range(len(ACTIONS)):
                stage_total = sum(
                    detail["action_patterns"][stage][action_id]
                    for stage in STAGES
                )

                if stage_total != detail["action_counts"][action_id]:
                    raise ValueError(
                        f"Stage action counts mismatch: "
                        f"model {seed}, environment seed {test_seed}"
                    )

            episodes.append({
                "training_seed": seed,
                **detail,
            })

    return episodes


def classify_episodes(episodes):
    for seed in SEEDS:
        model_episodes = [
            episode for episode in episodes
            if episode["training_seed"] == seed
        ]

        # Sort consistently when two episodes have equal scores.
        ordered = sorted(
            model_episodes,
            key=lambda episode: (
                episode["score"],
                episode["environment_seed"],
            ),
        )

        for episode in ordered:
            episode["group"] = "middle"

        for episode in ordered[:8]:
            episode["group"] = "weak"

        for episode in ordered[-8:]:
            episode["group"] = "strong"


def action_percentages(episode, stage=None):
    if stage is None:
        counts = np.asarray(episode["action_counts"], dtype=float)
    else:
        counts = np.asarray(
            episode["action_patterns"][stage],
            dtype=float,
        )

    total = counts.sum()

    if total == 0:
        raise ValueError("Cannot calculate action percentages for zero steps")

    return counts / total * 100


def average_action_percentages(episodes, stage=None):
    percentages = [
        action_percentages(episode, stage)
        for episode in episodes
    ]

    return np.mean(percentages, axis=0)


def as_action_dict(values):
    return {
        action: float(value)
        for action, value in zip(ACTIONS, values)
    }


def save_figure(filename):
    plt.savefig(OUTPUT_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close()


def analyze_score_distribution(episodes):
    scores = np.asarray(
        [episode["score"] for episode in episodes],
        dtype=float,
    )

    model_scores = [
        [
            episode["score"]
            for episode in episodes
            if episode["training_seed"] == seed
        ]
        for seed in SEEDS
    ]

    # Figure 1: Overall score histogram.
    plt.figure(figsize=(9, 5))
    plt.hist(scores, bins=15, edgecolor="white")
    plt.xlabel("Game score")
    plt.ylabel("Number of episodes")
    plt.title("PPO Test Score Distribution (150 Episodes)")
    plt.grid(axis="y", alpha=0.2)
    save_figure("01_score_histogram.png")

    # Figure 2: Score distributions for the five models.
    plt.figure(figsize=(9, 5))
    plt.boxplot(model_scores, tick_labels=[str(s) for s in SEEDS])
    plt.xlabel("PPO training seed")
    plt.ylabel("Game score")
    plt.title("PPO Score Distribution by Model")
    plt.grid(axis="y", alpha=0.2)
    save_figure("02_score_boxplot.png")

    return {
        "overall_mean": float(scores.mean()),
        "overall_median": float(np.median(scores)),
        "overall_min": float(scores.min()),
        "overall_max": float(scores.max()),
        "by_model": {
            str(seed): {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "q1": float(np.percentile(values, 25)),
                "q3": float(np.percentile(values, 75)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
            for seed, values in zip(SEEDS, model_scores)
        },
    }


def analyze_length_vs_score(episodes):
    lengths = np.asarray(
        [episode["episode_length"] for episode in episodes],
        dtype=float,
    )
    scores = np.asarray(
        [episode["score"] for episode in episodes],
        dtype=float,
    )

    if np.std(lengths) == 0 or np.std(scores) == 0:
        correlation = None
        correlation_label = "undefined"
    else:
        correlation = float(np.corrcoef(lengths, scores)[0, 1])
        correlation_label = f"{correlation:+.3f}"

    # Figure 3: Episode length versus score.
    plt.figure(figsize=(9, 5))
    plt.scatter(lengths, scores, alpha=0.65)
    plt.xlabel("Episode length (environment steps)")
    plt.ylabel("Game score")
    plt.title(
        "Episode Length vs. Game Score\n"
        f"Pearson correlation: r = {correlation_label}"
    )
    plt.grid(alpha=0.2)
    save_figure("03_length_vs_score.png")

    return {
        "pearson_r": correlation,
        "mean_episode_length": float(np.mean(lengths)),
        "min_episode_length": int(np.min(lengths)),
        "max_episode_length": int(np.max(lengths)),
    }


def analyze_action_frequencies(episodes):
    weak = [e for e in episodes if e["group"] == "weak"]
    strong = [e for e in episodes if e["group"] == "strong"]

    weak_pct = average_action_percentages(weak)
    strong_pct = average_action_percentages(strong)

    # Figure 4: Weak versus strong action frequencies.
    x = np.arange(len(ACTIONS))
    width = 0.38

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, weak_pct, width, label="Weak episodes")
    plt.bar(x + width / 2, strong_pct, width, label="Strong episodes")
    plt.xticks(x, ACTIONS, rotation=20)
    plt.xlabel("Action")
    plt.ylabel("Mean action frequency (%)")
    plt.title("Action Frequencies: Weak vs. Strong Episodes")
    plt.legend()
    plt.grid(axis="y", alpha=0.2)
    save_figure("04_action_frequencies.png")

    return {
        "weak_episode_count": len(weak),
        "strong_episode_count": len(strong),
        "weak_percentages": as_action_dict(weak_pct),
        "strong_percentages": as_action_dict(strong_pct),
    }


def analyze_episode_endings(episodes):
    terminated = [e for e in episodes if e["terminated"]]
    truncated = [
        e for e in episodes
        if e["truncated"] and not e["terminated"]
    ]

    labels = ["Terminated", "Truncated"]
    groups = [terminated, truncated]

    counts = [len(group) for group in groups]
    mean_scores = [
        float(np.mean([e["score"] for e in group]))
        if group else None
        for group in groups
    ]

    # Figure 5: Ending counts and mean scores.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].bar(labels, counts)
    axes[0].set_title("Number of Episodes")
    axes[0].set_ylabel("Episode count")

    for i, count in enumerate(counts):
        axes[0].text(i, count, str(count), ha="center", va="bottom")

    axes[1].bar(
        labels,
        [value if value is not None else 0 for value in mean_scores],
    )
    axes[1].set_title("Mean Game Score by Ending Type")
    axes[1].set_ylabel("Mean game score")

    for i, value in enumerate(mean_scores):
        if value is None:
            axes[1].text(
                i, 0, "No episodes", ha="center", va="bottom"
            )

    fig.suptitle("PPO Episode Endings")
    fig.tight_layout()
    save_figure("05_episode_endings.png")

    return {
        "terminated": {
            "count": counts[0],
            "mean_score": mean_scores[0],
        },
        "truncated": {
            "count": counts[1],
            "mean_score": mean_scores[1],
        },
    }


def analyze_action_patterns(episodes):
    groups = {
        "weak": [e for e in episodes if e["group"] == "weak"],
        "strong": [e for e in episodes if e["group"] == "strong"],
    }

    matrices = {}
    for name, group in groups.items():
        matrices[name] = np.column_stack([
            average_action_percentages(group, stage)
            for stage in STAGES
        ])

    # Figure 6: Two action-pattern heatmaps.
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5), sharex=True, sharey=True
    )

    max_value = max(matrix.max() for matrix in matrices.values())

    for ax, name in zip(axes, ["weak", "strong"]):
        matrix = matrices[name]

        im = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=max_value,
            aspect="auto",
        )

        ax.set_xticks(range(3), ["Beginning", "Middle", "End"])
        ax.set_yticks(range(len(ACTIONS)), ACTIONS)
        ax.set_title(f"{name.title()} Episodes")

        for action_id in range(len(ACTIONS)):
            for stage_id in range(3):
                value = matrix[action_id, stage_id]
                ax.text(
                    stage_id,
                    action_id,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if value > max_value / 2 else "black",
                    fontsize=9,
                )

    fig.colorbar(
        im,
        ax=axes,
        label="Mean action frequency (%)",
        shrink=0.85,
    )
    fig.suptitle("Action Patterns Across Episode Stages")
    save_figure("06_action_patterns.png")

    return {
        group: {
            stage: as_action_dict(matrices[group][:, stage_id])
            for stage_id, stage in enumerate(STAGES)
        }
        for group in groups
    }


def analyze_model_consistency(episodes):
    differences = []
    by_model = {}

    for seed in SEEDS:
        model_episodes = [
            e for e in episodes if e["training_seed"] == seed
        ]

        weak = [e for e in model_episodes if e["group"] == "weak"]
        strong = [e for e in model_episodes if e["group"] == "strong"]

        # Positive means more frequent in strong episodes.
        difference = (
            average_action_percentages(strong)
            - average_action_percentages(weak)
        )

        differences.append(difference)
        by_model[str(seed)] = as_action_dict(difference)

    matrix = np.asarray(differences)

    # Figure 7: Consistency heatmap.
    maximum = max(float(np.abs(matrix).max()), 1.0)

    fig, ax = plt.subplots(figsize=(11, 5))

    im = ax.imshow(
        matrix,
        cmap="RdBu",
        vmin=-maximum,
        vmax=maximum,
        aspect="auto",
    )

    ax.set_xticks(range(len(ACTIONS)), ACTIONS, rotation=20)
    ax.set_yticks(range(len(SEEDS)), [str(s) for s in SEEDS])
    ax.set_xlabel("Action")
    ax.set_ylabel("PPO training seed")
    ax.set_title(
        "Action Frequency Differences Across Models\n"
        "Strong % − Weak %"
    )

    for row in range(len(SEEDS)):
        for col in range(len(ACTIONS)):
            value = matrix[row, col]
            ax.text(
                col,
                row,
                f"{value:+.1f}",
                ha="center",
                va="center",
                color="white" if abs(value) > maximum / 2 else "black",
                fontsize=9,
            )

    fig.colorbar(
        im,
        ax=ax,
        label="Strong − weak (percentage points)",
    )
    fig.tight_layout()
    save_figure("07_model_consistency.png")

    return {
        "difference_definition": "strong_percentage - weak_percentage",
        "differences_by_model": by_model,
        "models_more_frequent_in_strong": {
            action: int(np.sum(matrix[:, i] > 0))
            for i, action in enumerate(ACTIONS)
        },
        "models_more_frequent_in_weak": {
            action: int(np.sum(matrix[:, i] < 0))
            for i, action in enumerate(ACTIONS)
        },
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(
        algorithm="ppo",
        experiment="error_analysis",
        output_dir=OUTPUT_DIR,
    )

    episodes = load_episodes()
    classify_episodes(episodes)

    logger.info("Loaded %s test episodes", len(episodes))

    results = {
        "episode_count": len(episodes),
        "model_seeds": SEEDS,
        "test_seeds": list(TEST_SEEDS),
        "action_names": ACTIONS,
        "group_definition": {
            "weak": "8 lowest-scoring episodes per model",
            "strong": "8 highest-scoring episodes per model",
            "middle": "remaining 14 episodes per model",
        },
    }

    results["score_distribution"] = analyze_score_distribution(episodes)
    logger.info("Analysis 1/6 complete: score distribution")

    results["length_vs_score"] = analyze_length_vs_score(episodes)
    logger.info("Analysis 2/6 complete: episode length vs. score")

    results["action_frequencies"] = analyze_action_frequencies(episodes)
    logger.info("Analysis 3/6 complete: action frequencies")

    results["episode_endings"] = analyze_episode_endings(episodes)
    logger.info("Analysis 4/6 complete: episode endings")

    results["action_patterns"] = analyze_action_patterns(episodes)
    logger.info("Analysis 5/6 complete: action patterns")

    results["model_consistency"] = analyze_model_consistency(episodes)
    logger.info("Analysis 6/6 complete: model consistency")

    output_file = OUTPUT_DIR / "ppo_error_analysis.json"

    with open(output_file, "w") as file:
        json.dump(results, file, indent=2)

    logger.info("PPO error analysis completed!")
    logger.info("Results saved to %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()