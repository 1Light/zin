import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.common.logging import setup_logging
from src.gru.dataset import ActionSequenceDataset
from src.gru.model import ActionGRU


TRAIN_FILE = Path("results/gru/data/gru_train.json")
TEST_FILE = Path("results/gru/data/gru_test.json")
CHECKPOINT_PATH = Path("checkpoints/gru/best.pt")
OUTPUT_DIR = Path("results/gru/testing")

ACTIONS = [
    "NOOP", "FIRE", "UP", "RIGHT", "LEFT",
    "RIGHTFIRE", "LEFTFIRE",
]

NUM_ACTIONS = 7
SEQUENCE_LENGTH = 32
BATCH_SIZE = 256


def calculate_metrics(confusion):
    correct = int(np.trace(confusion))
    total = int(confusion.sum())

    actual = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    denominator = actual + predicted

    f1 = np.divide(
        2 * np.diag(confusion),
        denominator,
        out=np.zeros(NUM_ACTIONS, dtype=float),
        where=denominator != 0,
    )

    return {
        "accuracy": correct / total,
        "macro_f1": float(f1.mean()),
        "per_action_f1": {
            name: float(value)
            for name, value in zip(ACTIONS, f1)
        },
    }


def get_baseline_action():
    # Determine the most common next-action target from
    # training examples only, never validation or test data.
    with open(TRAIN_FILE) as file:
        data = json.load(file)

    counts = np.zeros(NUM_ACTIONS, dtype=np.int64)

    for actions in data["episodes"].values():
        if len(actions) > SEQUENCE_LENGTH:
            targets = actions[SEQUENCE_LENGTH:]
            counts += np.bincount(
                targets,
                minlength=NUM_ACTIONS,
            )

    if counts.sum() == 0:
        raise RuntimeError("No GRU training targets available.")

    return int(np.argmax(counts))


def evaluate_test(model, loader, baseline_action, device):
    model.eval()

    gru_confusion = np.zeros(
        (NUM_ACTIONS, NUM_ACTIONS), dtype=np.int64
    )
    baseline_confusion = np.zeros_like(gru_confusion)

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)

            logits = model(inputs)
            predictions = logits.argmax(dim=1).cpu().numpy()
            actual = targets.numpy()

            np.add.at(
                gru_confusion,
                (actual, predictions),
                1,
            )

            np.add.at(
                baseline_confusion,
                (actual, np.full_like(actual, baseline_action)),
                1,
            )

    return gru_confusion, baseline_confusion


def plot_comparison(gru_metrics, baseline_metrics):
    labels = ["Accuracy", "Macro-F1"]
    gru_values = [
        gru_metrics["accuracy"] * 100,
        gru_metrics["macro_f1"] * 100,
    ]
    baseline_values = [
        baseline_metrics["accuracy"] * 100,
        baseline_metrics["macro_f1"] * 100,
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    bars_gru = ax.bar(
        x - width / 2,
        gru_values,
        width,
        label="GRU",
    )

    bars_baseline = ax.bar(
        x + width / 2,
        baseline_values,
        width,
        label="Most-frequent-action baseline",
    )

    ax.bar_label(bars_gru, fmt="%.1f%%", padding=3)
    ax.bar_label(bars_baseline, fmt="%.1f%%", padding=3)

    ax.set_xticks(x, labels)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("GRU vs. Most-Frequent-Action Baseline")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "gru_vs_baseline.png",
        dpi=180,
    )
    plt.close(fig)


def plot_confusion_matrix(confusion):
    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(confusion, cmap="Blues")

    ax.set_xticks(range(NUM_ACTIONS), ACTIONS, rotation=35)
    ax.set_yticks(range(NUM_ACTIONS), ACTIONS)

    ax.set_xlabel("Predicted action")
    ax.set_ylabel("Actual PPO action")
    ax.set_title("GRU Next-Action Confusion Matrix")

    threshold = confusion.max() / 2

    for row in range(NUM_ACTIONS):
        for col in range(NUM_ACTIONS):
            value = confusion[row, col]

            ax.text(
                col,
                row,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=9,
            )

    fig.colorbar(image, ax=ax, label="Number of predictions")
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "gru_confusion_matrix.png",
        dpi=180,
    )
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(
        algorithm="gru",
        experiment="testing",
        output_dir=OUTPUT_DIR,
    )

    for path in [TRAIN_FILE, TEST_FILE, CHECKPOINT_PATH]:
        if not path.exists():
            raise RuntimeError(f"Required file is missing: {path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    if checkpoint["sequence_length"] != SEQUENCE_LENGTH:
        raise ValueError("GRU checkpoint sequence length mismatch.")

    model = ActionGRU().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_dataset = ActionSequenceDataset(
        TEST_FILE,
        sequence_length=SEQUENCE_LENGTH,
    )

    if len(test_dataset) == 0:
        raise RuntimeError("No GRU test examples available.")

    loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    baseline_action = get_baseline_action()

    logger.info(
        "Test examples: %s | Best checkpoint epoch: %s",
        len(test_dataset),
        checkpoint["epoch"],
    )
    logger.info(
        "Baseline always predicts: %s",
        ACTIONS[baseline_action],
    )

    gru_confusion, baseline_confusion = evaluate_test(
        model,
        loader,
        baseline_action,
        device,
    )

    gru_metrics = calculate_metrics(gru_confusion)
    baseline_metrics = calculate_metrics(baseline_confusion)

    results = {
        "checkpoint_epoch": checkpoint["epoch"],
        "sequence_length": SEQUENCE_LENGTH,
        "test_examples": len(test_dataset),
        "baseline_action": {
            "id": baseline_action,
            "name": ACTIONS[baseline_action],
        },
        "gru": gru_metrics,
        "baseline": baseline_metrics,
        "gru_confusion_matrix": gru_confusion.tolist(),
        "baseline_confusion_matrix": baseline_confusion.tolist(),
    }

    with open(OUTPUT_DIR / "gru_test_results.json", "w") as file:
        json.dump(results, file, indent=2)

    plot_comparison(gru_metrics, baseline_metrics)
    plot_confusion_matrix(gru_confusion)

    logger.info(
        "GRU | Accuracy: %.2f%% | Macro-F1: %.4f",
        gru_metrics["accuracy"] * 100,
        gru_metrics["macro_f1"],
    )

    logger.info(
        "Baseline | Accuracy: %.2f%% | Macro-F1: %.4f",
        baseline_metrics["accuracy"] * 100,
        baseline_metrics["macro_f1"],
    )

    logger.info("GRU testing completed!")


if __name__ == "__main__":
    main()