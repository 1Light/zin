import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.common.environment import make_pixel_environment
from src.ppo.model import ActorCritic
from src.ppo.rollout import collect_rollout


# Create the Atari environment and PPO model.
env = make_pixel_environment()
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ActorCritic(num_actions=env.action_space.n).to(device)

# Collect a short rollout for testing.
rollout = collect_rollout(
    env,
    model,
    num_steps=128,
    device=device,
)

# Check the recorded data.
for name, data in rollout.items():
    if hasattr(data, "shape"):
        print(f"{name}: {data.shape}")

assert rollout["observations"].shape == (128, 4, 84, 84)
assert rollout["actions"].shape == (128,)
assert rollout["clipped_rewards"].shape == (128,)
assert rollout["original_rewards"].shape == (128,)

# Verify reward clipping.
assert torch.equal(
    rollout["clipped_rewards"],
    torch.sign(rollout["original_rewards"]),
)
assert rollout["log_probs"].shape == (128,)
assert rollout["values"].shape == (128,)
assert rollout["next_values"].shape == (128,)
assert rollout["terminated"].shape == (128,)
assert rollout["truncated"].shape == (128,)
assert rollout["final_rollout_observation"].shape == (4, 84, 84)

print("Episodes ended:", (
    rollout["terminated"] | rollout["truncated"]
).sum().item())

env.close()
print("All rollout tests passed!")