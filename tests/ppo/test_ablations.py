import tempfile
from pathlib import Path

import torch

from src.common.environment import make_pixel_environment
from src.ppo.model import ActorCritic
from src.ppo.rollout import collect_rollout
from src.ppo.gae import compute_gae
from src.ppo.update import update_ppo


def main():
    experiments = [
        {
            "name": "no_frame_stacking",
            "stack_size": 1,
            "clip_rewards": True,
        },
        {
            "name": "no_reward_clipping",
            "stack_size": 4,
            "clip_rewards": False,
        },
    ]

    for experiment in experiments:
        name = experiment["name"]
        stack_size = experiment["stack_size"]
        clip_rewards = experiment["clip_rewards"]

        torch.manual_seed(42)

        # Create the appropriate environment and PPO model.
        env = make_pixel_environment(stack_size=stack_size)
        observation, _ = env.reset(seed=42)

        model = ActorCritic(input_channels=stack_size)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.00025)

        try:
            # Collect a small rollout from the real Assault environment.
            rollout = collect_rollout(
                env,
                model,
                num_steps=16,
                observation=observation,
            )

            assert rollout["observations"].shape == (
                16, stack_size, 84, 84
            )

            # Calculate advantages using the selected reward type.
            advantages, returns = compute_gae(
                rollout,
                clip_rewards=clip_rewards,
            )

            assert advantages.shape == (16,)
            assert returns.shape == (16,)

            # Verify that PPO updates its weights.
            old_weights = model.actor.weight.detach().clone()

            loss = update_ppo(
                model,
                optimizer,
                rollout,
                advantages,
                returns,
                minibatch_size=8,
                num_epochs=1,
                clip_range=0.2,
                entropy_coef=0.02,
            )

            assert torch.isfinite(torch.tensor(loss))
            assert not torch.equal(
                old_weights,
                model.actor.weight,
            )

            # Test checkpoint saving and loading.
            with tempfile.TemporaryDirectory() as directory:
                checkpoint_path = Path(directory) / "test_checkpoint.pt"

                torch.save(
                    {"model_state_dict": model.state_dict()},
                    checkpoint_path,
                )

                restored_model = ActorCritic(
                    input_channels=stack_size
                )

                checkpoint = torch.load(
                    checkpoint_path,
                    weights_only=True,
                )

                restored_model.load_state_dict(
                    checkpoint["model_state_dict"]
                )

                assert torch.equal(
                    model.actor.weight,
                    restored_model.actor.weight,
                )

            print(f"{name}: PASSED | Loss: {loss:.4f}")

        finally:
            env.close()

    print("All PPO ablation tests passed!")


if __name__ == "__main__":
    main()