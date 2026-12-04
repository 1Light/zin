import gymnasium as gym
from gymnasium.wrappers import RecordVideo, AtariPreprocessing, FrameStackObservation
import ale_py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import csv
import json
from torch.distributions import Categorical
import random
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path
from dqn.model import QNet
from dqn.utils.replay_buffer import ReplayBuffer
from dqn.utils.sample_action import sample_action
from dqn.utils.data import to_nn_input

def update(target_net, update_net, data, optimizer, gemma):
    s, a, r, s_next, terminate = data
    s, s_next = to_nn_input(s), to_nn_input(s_next)

    with torch.no_grad():
        target = r + (1 - terminate) * gemma * target_net(s_next).max(dim=-1).values
    q_values = update_net(s).gather(1, a.long().unsqueeze(1)).squeeze(1)
    loss = F.smooth_l1_loss(q_values, target)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(update_net.parameters(), 10.0)
    optimizer.step()
    return loss.item()

def training(
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        seed = 0,
        max_train_budget = 1_000_000,
        max_steps_episode = 27_000,
        capacity = 100_000,
        batch_size = 128,
        learning_rate = 1e-4,
        gemma = 0.99,
        C = 2000,
        run_dir = "runs/default",
        checkpoint_every = 100_000,
        terminal_on_life_loss = False
):
    # seed the agent's randomness: network init (torch), epsilon-greedy (random), numpy
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # one folder per run: config.json, train_log.csv, checkpoints
    config = dict(seed=seed, max_train_budget=max_train_budget, max_steps_episode=max_steps_episode,
                  capacity=capacity, batch_size=batch_size, learning_rate=learning_rate,
                  gemma=gemma, C=C, terminal_on_life_loss=terminal_on_life_loss)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    log_file = open(run_dir / "train_log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["trained_steps", "episode", "episode_return", "episode_length", "mean_loss"])
    episode = 0

    training_env = gym.make("ALE/Assault-v5",
                frameskip=1,
                )
    training_env = AtariPreprocessing(training_env, frame_skip=4, screen_size=84, grayscale_obs=True)
    training_env = FrameStackObservation(training_env, stack_size=4)  # obs: (4, 84, 84) uint8
    training_env.reset(seed=seed)
    training_env.action_space.seed(seed=seed)

    qnet = QNet().to(device)
    target_net = copy.deepcopy(qnet)
    optimizer = optim.Adam(qnet.parameters(), lr=learning_rate)

    replay_buffer = ReplayBuffer(device, capacity)

    trained_steps = 0

    for i in range(100):

        s, info = training_env.reset()
        lives = info["lives"]

        terminated, truncated, j = False, False, 1
        while not terminated and not truncated and (j <= max_steps_episode):

            a = sample_action(device, qnet, s)
            s_next, r, terminated, truncated, info = training_env.step(a)

            # life loss: terminal for the learning target only; the game itself continues
            life_lost = terminal_on_life_loss and info["lives"] < lives
            lives = info["lives"]
            replay_buffer.push(s, a, np.sign(r), s_next, terminated or life_lost)

            s, j = s_next, j + 1

    while trained_steps != max_train_budget:
        
        s, info = training_env.reset()
        lives = info["lives"]
        episode_return, losses = 0.0, []

        terminated, truncated, j = False, False, 1
        while not terminated and not truncated and (j <= max_steps_episode):
            if trained_steps == max_train_budget:
                break

            a = sample_action(device, qnet, s)
            s_next, r, terminated, truncated, info = training_env.step(a)

            # life loss: terminal for the learning target only; the game itself continues
            life_lost = terminal_on_life_loss and info["lives"] < lives
            lives = info["lives"]
            replay_buffer.push(s, a, np.sign(r), s_next, terminated or life_lost)
            # the latest sample seems very hard to be sampled

            data_batch = replay_buffer.sample(batch_size)

            losses.append(update(target_net, qnet, data_batch, optimizer, gemma))
            trained_steps += 1
            episode_return += r  # raw game score, not the clipped reward

            if trained_steps % C == 0:
                target_net.load_state_dict(qnet.state_dict())

            # checkpoint: save only the network weights
            if trained_steps % checkpoint_every == 0:
                torch.save(qnet.state_dict(), run_dir / f"qnet_step{trained_steps}.pt")

            s, j = s_next, j + 1

        # training log: one row per finished episode (skip the episode cut off by the budget)
        if terminated or truncated or j > max_steps_episode:
            episode += 1
            log.writerow([trained_steps, episode, episode_return, j - 1, float(np.mean(losses))])
            log_file.flush()  # write to disk now, so the log survives a crash

    log_file.close()
