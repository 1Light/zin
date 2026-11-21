import sys
from pathlib import Path

# Allow importing modules from the project's src directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src.common.environment import make_environment


env = make_environment()

observation, info = env.reset(seed=42)

print("Observation shape:", observation.shape)
print("Action space:", env.action_space)
print("Observation space:", env.observation_space)

action = env.action_space.sample()
observation, reward, terminated, truncated, info = env.step(action)

print("Sampled action:", action)
print("Reward:", reward)
print("Terminated:", terminated)
print("Truncated:", truncated)
print("Next observation shape:", observation.shape)

env.close()

# Test the pixel environment used by DQN and PPO.
from src.common.environment import make_pixel_environment

pixel_env = make_pixel_environment()

observation, info = pixel_env.reset(seed=42)

print("\nProcessed observation shape:", observation.shape)
print("Processed observation dtype:", observation.dtype)
print("Processed action space:", pixel_env.action_space)

observation, reward, terminated, truncated, info = pixel_env.step(0)

print("Next processed observation shape:", observation.shape)

pixel_env.close()