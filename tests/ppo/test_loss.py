import torch

from src.ppo.model import ActorCritic
from src.ppo.loss import compute_ppo_loss

# Create the model and a minibatch of 8 sample observations.
model = ActorCritic()
observations = torch.randint(0, 256, (8, 4, 84, 84), dtype=torch.uint8)

# Simulate actions and probabilities collected during a rollout.
with torch.no_grad():
    distribution, _ = model(observations)
    actions = distribution.sample()
    old_log_probs = distribution.log_prob(actions)

# Sample advantages and estimated returns.
advantages = torch.randn(8)
returns = torch.randn(8)

# Calculate the PPO losses.
total_loss, actor_loss, critic_loss, entropy = compute_ppo_loss(
    model,
    observations,
    actions,
    old_log_probs,
    advantages,
    returns,
)

# Check the loss values.
for name, value in [
    ("Total loss", total_loss),
    ("Actor loss", actor_loss),
    ("Critic loss", critic_loss),
    ("Entropy", entropy),
]:
    assert torch.isfinite(value), f"{name} is not finite"
    print(f"{name}: {value.item():.4f}")

assert critic_loss >= 0
assert entropy >= 0

# Check that backpropagation produces gradients.
total_loss.backward()

assert model.cnn[0].weight.grad is not None
assert model.actor.weight.grad is not None
assert model.critic.weight.grad is not None

print("PPO loss test passed!")