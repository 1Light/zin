import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.ppo.gae import compute_gae


def make_rollout(rewards, values, next_values, terminated, truncated):
    return {
        "clipped_rewards": torch.tensor(rewards, dtype=torch.float32),
        "values": torch.tensor(values, dtype=torch.float32),
        "next_values": torch.tensor(next_values, dtype=torch.float32),
        "terminated": torch.tensor(terminated, dtype=torch.bool),
        "truncated": torch.tensor(truncated, dtype=torch.bool),
    }


# Test 1: Episode terminates at the last step.
rollout = make_rollout(
    rewards=[1, 1],
    values=[2, 1],
    next_values=[1, 100],
    terminated=[False, True],
    truncated=[False, False],
)
advantages, returns = compute_gae(rollout, gamma=1.0, gae_lambda=1.0)

assert torch.allclose(advantages, torch.tensor([0.0, 0.0]))
assert torch.allclose(returns, torch.tensor([2.0, 1.0]))
print("Test 1 passed: termination")


# Test 2: Episode truncates, then a new episode starts.
rollout = make_rollout(
    rewards=[1, 1],
    values=[2, 5],
    next_values=[3, 6],
    terminated=[False, False],
    truncated=[True, False],
)
advantages, returns = compute_gae(rollout, gamma=1.0, gae_lambda=1.0)

assert torch.allclose(advantages, torch.tensor([2.0, 2.0]))
assert torch.allclose(returns, torch.tensor([4.0, 7.0]))
print("Test 2 passed: truncation")


# Test 3: Rollout ends while the episode is still running.
rollout = make_rollout(
    rewards=[1, 1],
    values=[2, 3],
    next_values=[3, 4],
    terminated=[False, False],
    truncated=[False, False],
)
advantages, returns = compute_gae(rollout, gamma=1.0, gae_lambda=1.0)

assert torch.allclose(advantages, torch.tensor([4.0, 2.0]))
assert torch.allclose(returns, torch.tensor([6.0, 5.0]))
print("Test 3 passed: unfinished rollout")

print("All GAE tests passed!")
