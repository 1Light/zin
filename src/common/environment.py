from pathlib import Path

import ale_py
import gymnasium as gym
import yaml


CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "environment.yaml"


def make_environment():
    # Read our shared environment settings.
    with open(CONFIG_PATH) as file:
        config = yaml.safe_load(file)["environment"]

    # Make Atari environments available to Gymnasium.
    gym.register_envs(ale_py)

    # Create Assault using the agreed game settings.
    env = gym.make(
        config["id"],
        frameskip=config["frame_skip"],
        repeat_action_probability=config["repeat_action_probability"],
        full_action_space=config["full_action_space"],
    )

    # Limit the number of agent steps in each episode.
    env = gym.wrappers.TimeLimit(
        env,
        max_episode_steps=config["max_episode_steps"],
    )

    return env


def make_pixel_environment(stack_size=4):
    # Create Atari Assault with our shared game settings.
    env = make_environment()

    # Convert RGB images to grayscale and resize them to 84x84.
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=0,
        frame_skip=1,  # Avoid skipping frames twice.
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        scale_obs=False,
    )

    # Stack the requested number of recent screenshots.
    # Original PPO: (4, 84, 84)
    # Frame-stacking ablation: (1, 84, 84)
    env = gym.wrappers.FrameStackObservation(
        env,
        stack_size=stack_size,
    )

    return env