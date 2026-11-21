import copy
import pickle
import torch

import numpy as np


def save_environment_state(env, observation):
    preprocessing = env.env
    time_limit = preprocessing.env

    state = {
        # Atari game state, including emulator state.
        "ale_state": pickle.dumps(
            env.unwrapped.ale.cloneSystemState()
        ),

        # Four frames used by the PPO model.
        "frame_stack": [
            torch.as_tensor(np.array(frame, copy=True))
            for frame in env.obs_queue
        ],

        # Current observation.
        "observation": torch.as_tensor(
            np.array(observation, copy=True)
        ),

        # Atari preprocessing state.
        "lives": preprocessing.lives,
        "game_over": preprocessing.game_over,

        # Episode progress.
        "elapsed_steps": time_limit._elapsed_steps,

        # Environment random generator.
        "rng_state": copy.deepcopy(
            env.unwrapped.np_random.bit_generator.state
        ),
    }

    # Preserve preprocessing buffers if present.
    if hasattr(preprocessing, "obs_buffer"):
        state["obs_buffer"] = [
            torch.as_tensor(np.array(frame, copy=True))
            for frame in preprocessing.obs_buffer
        ]

    return state


def restore_environment_state(env, state):
    preprocessing = env.env
    time_limit = preprocessing.env

    # Restore the Atari game.
    ale_state = pickle.loads(state["ale_state"])
    env.unwrapped.ale.restoreSystemState(ale_state)

    # Restore the four stacked frames.
    env.obs_queue.clear()
    env.obs_queue.extend(
        frame.cpu().numpy().copy()
        for frame in state["frame_stack"]
    )

    # Restore Atari preprocessing information.
    preprocessing.lives = state["lives"]
    preprocessing.game_over = state["game_over"]

    if "obs_buffer" in state:
        for target, source in zip(
            preprocessing.obs_buffer,
            state["obs_buffer"],
        ):
            target[:] = source.cpu().numpy()

    # Restore episode progress and randomness.
    time_limit._elapsed_steps = state["elapsed_steps"]
    env.unwrapped.np_random.bit_generator.state = state["rng_state"]

    return state["observation"].cpu().numpy().copy()
