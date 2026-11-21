import tempfile
from pathlib import Path

import torch

from src.common.environment import make_pixel_environment
from src.common.environment_state import save_environment_state
from src.ppo.model import ActorCritic


def main():
    env = make_pixel_environment()
    observation, _ = env.reset(seed=42)

    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    # Build a sample recovery checkpoint.
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "steps_completed": 100_000,
        "best_score": 500.0,
        "validation_results": {100_000: 500.0},
        "environment_state": save_environment_state(env, observation),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": None,
    }

    # Save and reload the checkpoint.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test_checkpoint.pt"

        torch.save(checkpoint, path)
        print("Checkpoint saving: PASSED")

        try:
            loaded = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            assert loaded["steps_completed"] == 100_000
            assert "environment_state" in loaded

            print("Checkpoint loading: PASSED")

        except Exception as error:
            print("Checkpoint loading: FAILED")
            print(type(error).__name__, str(error))

    env.close()


if __name__ == "__main__":
    main()
