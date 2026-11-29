import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.common.logging import setup_logging
from src.gru.dataset import ActionSequenceDataset
from src.gru.model import ActionGRU


TRAIN_FILE = Path("results/gru/data/gru_train.json")
VALIDATION_FILE = Path("results/gru/data/gru_validation.json")

CHECKPOINT_DIR = Path("checkpoints/gru")
RESULTS_DIR = Path("results/gru/training")

BATCH_SIZE = 256
MAX_EPOCHS = 20
PATIENCE = 5
LEARNING_RATE = 0.001
SEQUENCE_LENGTH = 32
SEED = 42
NUM_ACTIONS = 7


def save_json(path, data):
    temporary = path.with_suffix(".tmp")

    with open(temporary, "w") as file:
        json.dump(data, file, indent=2)

    temporary.replace(path)


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    confusion = torch.zeros(
        (NUM_ACTIONS, NUM_ACTIONS), dtype=torch.long
    )

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)
            predictions = logits.argmax(dim=1)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (predictions == targets).sum().item()
            total_examples += batch_size

            indices = targets * NUM_ACTIONS + predictions
            counts = torch.bincount(
                indices.cpu(),
                minlength=NUM_ACTIONS * NUM_ACTIONS,
            )
            confusion += counts.reshape(NUM_ACTIONS, NUM_ACTIONS)

    tp = confusion.diag().float()
    actual = confusion.sum(dim=1).float()
    predicted = confusion.sum(dim=0).float()

    # F1 for each action, treating undefined values as zero.
    denominator = actual + predicted
    f1 = torch.where(
        denominator > 0,
        2 * tp / denominator.clamp(min=1),
        torch.zeros_like(tp),
    )

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "macro_f1": f1.mean().item(),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(
        algorithm="gru",
        experiment="training",
        output_dir=RESULTS_DIR,
    )

    if not TRAIN_FILE.exists() or not VALIDATION_FILE.exists():
        raise RuntimeError(
            "GRU training or validation data is missing. "
            "Run scripts.gru.generate_gru_data first."
        )

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_dataset = ActionSequenceDataset(
        TRAIN_FILE, sequence_length=SEQUENCE_LENGTH
    )
    validation_dataset = ActionSequenceDataset(
        VALIDATION_FILE, sequence_length=SEQUENCE_LENGTH
    )

    if len(train_dataset) == 0 or len(validation_dataset) == 0:
        raise RuntimeError("GRU dataset contains no training examples.")

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    logger.info(
        "Dataset | Training examples: %s | Validation examples: %s",
        len(train_dataset),
        len(validation_dataset),
    )

    model = ActionGRU().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    criterion = nn.CrossEntropyLoss()

    best_path = CHECKPOINT_DIR / "best.pt"
    latest_path = CHECKPOINT_DIR / "latest.pt"
    history_path = RESULTS_DIR / "gru_training_history.json"

    start_epoch = 1
    best_accuracy = -1.0
    epochs_without_improvement = 0
    history = []

    # Resume an interrupted training run.
    if latest_path.exists():
        checkpoint = torch.load(
            latest_path,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_accuracy = checkpoint["best_accuracy"]
        epochs_without_improvement = checkpoint[
            "epochs_without_improvement"
        ]
        history = checkpoint["history"]

        if not best_path.exists():
            raise RuntimeError("Missing best GRU checkpoint.")

        logger.info(
            "Resuming GRU training from epoch %s",
            start_epoch,
        )

    if start_epoch > MAX_EPOCHS or epochs_without_improvement >= PATIENCE:
        logger.info("GRU training already completed.")
        return

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        model.train()

        # Use a reproducible shuffle for each epoch.
        generator = torch.Generator().manual_seed(SEED + epoch)

        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
        )

        total_loss = 0.0
        total_examples = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_examples += batch_size

        train_loss = total_loss / total_examples

        # Validation uses the same held-out episodes every epoch.
        validation = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )

        improved = validation["accuracy"] > best_accuracy

        if improved:
            best_accuracy = validation["accuracy"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_macro_f1": validation["macro_f1"],
        }

        history.append(epoch_result)

        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_accuracy": best_accuracy,
            "epochs_without_improvement": epochs_without_improvement,
            "history": history,
            "sequence_length": SEQUENCE_LENGTH,
            "training_seed": SEED,
        }

        if improved:
            save_checkpoint(best_path, checkpoint_state)

        save_checkpoint(latest_path, checkpoint_state)
        save_json(history_path, history)

        logger.info(
            "Epoch %s/%s | Train loss: %.4f | "
            "Val loss: %.4f | Val accuracy: %.2f%% | "
            "Val Macro-F1: %.4f | Patience: %s/%s",
            epoch,
            MAX_EPOCHS,
            train_loss,
            validation["loss"],
            validation["accuracy"] * 100,
            validation["macro_f1"],
            epochs_without_improvement,
            PATIENCE,
        )

        if epochs_without_improvement >= PATIENCE:
            logger.info("Early stopping triggered at epoch %s", epoch)
            break

    logger.info(
        "GRU training completed | Best validation accuracy: %.2f%%",
        best_accuracy * 100,
    )


if __name__ == "__main__":
    main()