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
from dqn.model import make_qnet
from dqn.utils.replay_buffer import ReplayBuffer
from dqn.utils.sample_action import sample_action
from dqn.utils.data import to_nn_input
from dqn.utils.env import make_env, obs_shape

def td_target(target_net, update_net, r, s_next, terminate, gemma, double=False):
    """TD target. DQN: max_a Q_target(s', a). Double DQN (van Hasselt et al., 2016): the online
    network picks the action, the target network values it: Q_target(s', argmax_a Q_online(s', a))."""
    with torch.no_grad():
        q_next = target_net(s_next)
        if double:
            a_next = update_net(s_next).argmax(dim=-1, keepdim=True)
            next_value = q_next.gather(1, a_next).squeeze(1)
        else:
            next_value = q_next.max(dim=-1).values
        return r + (1 - terminate) * gemma * next_value

def update(target_net, update_net, data, optimizer, gemma, double=False):
    s, a, r, s_next, terminate = data
    s, s_next = to_nn_input(s), to_nn_input(s_next)

    target = td_target(target_net, update_net, r, s_next, terminate, gemma, double)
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
        terminal_on_life_loss = False,
        frame_stack = 4,
        obs_type = "pixels",
        reward_clipping = True,
        reward_scale = 0.01,
        dueling = False,
        double = False
):
    # seed the agent's randomness: network init (torch), epsilon-greedy (random), numpy
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # one folder per run: config.json, train_log.csv, checkpoints
    config = dict(seed=seed, max_train_budget=max_train_budget, max_steps_episode=max_steps_episode,
                  capacity=capacity, batch_size=batch_size, learning_rate=learning_rate,
                  gemma=gemma, C=C, terminal_on_life_loss=terminal_on_life_loss,
                  frame_stack=frame_stack, obs_type=obs_type,
                  reward_clipping=reward_clipping, reward_scale=reward_scale, dueling=dueling,
                  double=double)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    log_file = open(run_dir / "train_log.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["trained_steps", "episode", "episode_return", "episode_length", "mean_loss"])
    episode = 0

    # obs: (frame_stack, 84, 84) uint8 for pixels, (frame_stack, 128) uint8 for RAM
    training_env = make_env(frame_stack=frame_stack, obs_type=obs_type)
    training_env.reset(seed=seed)
    training_env.action_space.seed(seed=seed)

    qnet = make_qnet(frame_stack=frame_stack, obs_type=obs_type, dueling=dueling).to(device)
    target_net = copy.deepcopy(qnet)
    optimizer = optim.Adam(qnet.parameters(), lr=learning_rate)

    replay_buffer = ReplayBuffer(device, capacity, obs_shape=obs_shape(frame_stack, obs_type))

    def train_reward(r):
        # reward used in the learning target: sign clipping, or the raw score times a fixed scale
        return np.sign(r) if reward_clipping else r * reward_scale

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
            replay_buffer.push(s, a, train_reward(r), s_next, terminated or life_lost)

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
            replay_buffer.push(s, a, train_reward(r), s_next, terminated or life_lost)
            # the latest sample seems very hard to be sampled

            data_batch = replay_buffer.sample(batch_size)

            losses.append(update(target_net, qnet, data_batch, optimizer, gemma, double))
            trained_steps += 1
            episode_return += r  # raw game score, not the clipped reward

            if trained_steps % C == 0:
                target_net.load_state_dict(qnet.state_dict())

            # checkpoint: save only the network weights. Write to a temp file and rename, so a
            # job killed mid-save never leaves a truncated file (orchestrate --resume treats the
            # last checkpoint of a run as "this run is finished")
            if trained_steps % checkpoint_every == 0:
                tmp = run_dir / f"qnet_step{trained_steps}.pt.tmp"
                torch.save(qnet.state_dict(), tmp)
                tmp.replace(run_dir / f"qnet_step{trained_steps}.pt")

            s, j = s_next, j + 1

        # training log: one row per finished episode (skip the episode cut off by the budget)
        if terminated or truncated or j > max_steps_episode:
            episode += 1
            log.writerow([trained_steps, episode, episode_return, j - 1, float(np.mean(losses))])
            log_file.flush()  # write to disk now, so the log survives a crash

    log_file.close()
