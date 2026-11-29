
import hashlib
import json
from pathlib import Path

import torch

from src.common.environment import make_pixel_environment
from src.common.logging import setup_logging
from src.ppo.model import ActorCritic


CHECKPOINT_PATH = Path("checkpoints/ppo/final/best_seed_104.pt")
OUTPUT_DIR = Path("results/gru/data")

SPLITS = {
    "train": range(2000, 2200),
    "validation": range(3000, 3050),
    "test": range(4000, 4050),
}


def save_json(path, data):
    temporary_path = path.with_suffix(".tmp")

    with open(temporary_path, "w") as file:
        json.dump(data, file, indent=2)

    temporary_path.replace(path)


def generate_episode(env, model, seed, device):
    observation, _ = env.reset(seed=seed)
    actions = []

    while True:
        state = torch.as_tensor(
            observation, device=device
        ).unsqueeze(0)

        with torch.no_grad():
            distribution, _ = model(state)
            action = distribution.probs.argmax(dim=-1).item()

        actions.append(action)

        observation, _, terminated, truncated, _ = env.step(action)

        if terminated or truncated:
            break

    return actions


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(
        algorithm="gru",
        experiment="data_generation",
        output_dir=OUTPUT_DIR,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    checkpoint_hash = hashlib.sha256(
        CHECKPOINT_PATH.read_bytes()
    ).hexdigest()

    model = ActorCritic().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    env = make_pixel_environment(stack_size=4)

    try:
        for split, seeds in SPLITS.items():
            output_path = OUTPUT_DIR / f"gru_{split}.json"

            if output_path.exists():
                with open(output_path) as file:
                    data = json.load(file)

                if data["checkpoint_hash"] != checkpoint_hash:
                    raise RuntimeError(
                        f"Checkpoint changed for {split}. "
                        "Existing sequences cannot be reused."
                    )
            else:
                data = {
                    "ppo_training_seed": 104,
                    "checkpoint_step": checkpoint["steps_completed"],
                    "checkpoint_hash": checkpoint_hash,
                    "episodes": {},
                }

            logger.info(
                "Generating %s dataset: %s episodes",
                split,
                len(seeds),
            )

            for seed in seeds:
                seed_key = str(seed)

                if seed_key in data["episodes"]:
                    logger.info(
                        "Skipping completed %s episode %s",
                        split,
                        seed,
                    )
                    continue

                actions = generate_episode(
                    env, model, seed, device
                )

                data["episodes"][seed_key] = actions
                save_json(output_path, data)

                logger.info(
                    "%s episode %s completed | Actions: %s",
                    split,
                    seed,
                    len(actions),
                )

            logger.info(
                "%s dataset completed: %s episodes",
                split,
                len(data["episodes"]),
            )

    finally:
        env.close()

    logger.info("GRU data generation completed!")


if __name__ == "__main__":
    main()