import numpy as np

from src.common.environment import make_pixel_environment
from src.common.environment_state import (
    save_environment_state,
    restore_environment_state,
)


def main():
    # Play 20 steps in the original environment.
    env1 = make_pixel_environment()
    observation, _ = env1.reset(seed=42)

    for _ in range(20):
        observation, _, terminated, truncated, _ = env1.step(1)
        assert not (terminated or truncated)

    # Save the game at step 20.
    saved_state = save_environment_state(env1, observation)

    # Restore it into a new environment.
    env2 = make_pixel_environment()
    env2.reset(seed=42)
    restored_observation = restore_environment_state(env2, saved_state)

    assert np.array_equal(observation, restored_observation)

    # Both environments should now behave identically.
    for action in [1, 2, 3, 4, 5, 6, 0, 1, 2, 3]:
        obs1, reward1, terminated1, truncated1, _ = env1.step(action)
        obs2, reward2, terminated2, truncated2, _ = env2.step(action)

        assert np.array_equal(obs1, obs2), "Observations differ!"
        assert reward1 == reward2, "Rewards differ!"
        assert terminated1 == terminated2, "Termination differs!"
        assert truncated1 == truncated2, "Truncation differs!"

    env1.close()
    env2.close()

    print("Environment recovery test passed!")


if __name__ == "__main__":
    main()
