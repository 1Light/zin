import sys
from pathlib import Path

import torch

# Allow imports from the project's src directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.common.environment import make_pixel_environment
from src.ppo.model import ActorCritic


env = make_pixel_environment()
observation, info = env.reset(seed=42)

model = ActorCritic(num_actions=env.action_space.n)

# Add a batch dimension: (4, 84, 84) -> (1, 4, 84, 84).
state = torch.as_tensor(observation).unsqueeze(0)

with torch.no_grad():
    distribution, value = model(state)
    action = distribution.sample()

print("Input shape:", state.shape)
print("Action probabilities:", distribution.probs)
print("Probability sum:", distribution.probs.sum().item())
print("Actor output shape:", distribution.probs.shape)
print("Critic output shape:", value.shape)
print("Selected action:", action.item())

assert distribution.probs.shape == (1, 7)
assert value.shape == (1,)
assert 0 <= action.item() < 7
assert torch.allclose(distribution.probs.sum(), torch.tensor(1.0))

env.close()
print("All PPO model tests passed!")