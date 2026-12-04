import gymnasium as gym
from gymnasium.wrappers import RecordVideo, AtariPreprocessing, FrameStackObservation
import ale_py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from torch.distributions import Categorical
import random
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path
from dqn.model import QNet
from dqn.utils.replay_buffer import ReplayBuffer
from dqn.utils.sample_action import sample_action

def evaluate(
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        seed = 0,
        qnet = None
):
    eval_env = gym.make("ALE/Assault-v5",
                frameskip=1,
                )
    eval_env = AtariPreprocessing(eval_env, frame_skip=4, screen_size=84, grayscale_obs=True)
    eval_env = FrameStackObservation(eval_env, stack_size=4)  # obs: (4, 84, 84) uint8
  
    s, info = eval_env.reset(seed=seed)

    terminated, truncated, total_return = False, False, 0
    while not terminated and not truncated:

        a = sample_action(device, qnet, s, eps=0.01)
        s_next, r, terminated, truncated, _ = eval_env.step(a)

        s, total_return = s_next, total_return + r

    return total_return