import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import ale_py
import numpy as np

RAM_SIZE = 128
SCREEN_SIZE = 84


class RamObservation(gym.ObservationWrapper):
    """Replace the preprocessed screen with the 128-byte console RAM of the same step.

    It sits on top of AtariPreprocessing, so noop resets, frame skip and sticky
    actions are exactly the same as for pixel input; only what the agent sees changes.
    """

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, (RAM_SIZE,), dtype=np.uint8)

    def observation(self, observation):
        # copy: the frame stack keeps references, so each step needs its own array
        return np.array(self.env.unwrapped.ale.getRAM(), dtype=np.uint8, copy=True)


def obs_shape(frame_stack=4, obs_type="pixels"):
    """Shape of one stacked observation, as stored in the replay buffer."""
    if obs_type == "pixels":
        return (frame_stack, SCREEN_SIZE, SCREEN_SIZE)
    if obs_type == "ram":
        return (frame_stack, RAM_SIZE)
    raise ValueError(f"unknown obs_type: {obs_type}")


def make_env(frame_stack=4, obs_type="pixels"):
    """ALE/Assault-v5 with the project's preprocessing.

    pixels: (frame_stack, 84, 84) uint8 grayscale frames
    ram:    (frame_stack, 128) uint8 RAM bytes
    """
    obs_shape(frame_stack, obs_type)  # validate obs_type early
    env = gym.make("ALE/Assault-v5", frameskip=1)
    env = AtariPreprocessing(env, frame_skip=4, screen_size=SCREEN_SIZE, grayscale_obs=True)
    if obs_type == "ram":
        env = RamObservation(env)
    env = FrameStackObservation(env, stack_size=frame_stack)
    return env
