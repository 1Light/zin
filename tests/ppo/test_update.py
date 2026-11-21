
import torch

from src.ppo.model import ActorCritic
from src.ppo.update import update_ppo


def main():
    torch.manual_seed(42)

    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    # Create a small rollout of 16 experiences.
    observations = torch.randint(
        0, 256, (16, 4, 84, 84), dtype=torch.uint8
    )

    with torch.no_grad():
        distribution, _ = model(observations)
        actions = distribution.sample()
        old_log_probs = distribution.log_prob(actions)

    rollout = {
        "observations": observations,
        "actions": actions,
        "log_probs": old_log_probs,
    }

    advantages = torch.randn(16)
    returns = torch.randn(16)

    # Save the original weights.
    old_weights = model.actor.weight.detach().clone()

    # Perform PPO updates.
    loss = update_ppo(
        model,
        optimizer,
        rollout,
        advantages,
        returns,
        minibatch_size=8,
        num_epochs=2,
    )

    # Check that the weights changed.
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(old_weights, model.actor.weight)

    print(f"Average loss: {loss:.4f}")
    print("PPO model update test passed!")


if __name__ == "__main__":
    main()
