import random
from dataclasses import dataclass
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "environment.yaml"
@dataclass
class Config:
    env_id: str = "ALE/Assault-v5"
    seed: int = 42
    total_steps: int = 2_000_000
    buffer_size: int = 100_000
    batch_size: int = 32
    gamma: float = 0.99
    lr: float = 1e-4
    learning_starts: int = 50_000
    train_every: int = 4
    target_update_every: int = 10_000
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 250_000
    eval_episodes: int = 5


cfg = Config()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def make_env(env_id: str, frame_stack: int = 4, render_mode: str | None = None):
    gym.register_envs(ale_py)
    env = gym.make(
        env_id,
        frameskip=1,
        repeat_action_probability=0.25,
        render_mode=render_mode,
        full_action_space=False,
    )
    env = gym.wrappers.AtariPreprocessing(
        env,
        frame_skip=4,
        screen_size=84,
        grayscale_obs=True,
        scale_obs=False,
        noop_max=30,
        terminal_on_life_loss=False,
    )
    env = gym.wrappers.FrameStackObservation(env, stack_size=frame_stack)
    return env


class ReplayBuffer:
    def __init__(self, capacity: int, obs_shape: tuple, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size: int):
        idx = np.random.randint(low=0, high=self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).to(self.device),
            torch.from_numpy(self.actions[idx]).to(self.device),
            torch.from_numpy(self.rewards[idx]).to(self.device),
            torch.from_numpy(self.next_obs[idx]).to(self.device),
            torch.from_numpy(self.dones[idx]).to(self.device),
        )


class QNetwork(nn.Module):
    def __init__(self, in_channels: int, n_actions: int):
        super().__init__()
        conv1 = nn.Conv2d(in_channels, 32, 8, 4)
        conv2 = nn.Conv2d(32, 64, 4, 2)
        conv3 = nn.Conv2d(64, 64, 3, 1)
        self.features = nn.Sequential(
            conv1, nn.ReLU(), conv2, nn.ReLU(), conv3, nn.ReLU(), nn.Flatten()
        )
        self.head = nn.Sequential(
            nn.Linear(3136, 512), nn.ReLU(), nn.Linear(512, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        return self.head(self.features(x))


def epsilon_at(step: int, cfg: Config) -> float:
    fraction = min(1.0, step / cfg.eps_decay_steps)
    eps = cfg.eps_start + fraction * (cfg.eps_end - cfg.eps_start)
    return eps


def select_action(
    q_net: QNetwork, obs: np.ndarray, epsilon: float, n_actions: int
) -> int:
    if random.random() < epsilon:
        return random.randrange(n_actions)
    with torch.no_grad():
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device)
        q_values = q_net(obs_t)
        action = q_values.argmax(dim=1).item()
    return action


def compute_loss(q_net, target_net, batch, gamma: float) -> torch.Tensor:
    obs, actions, rewards, next_obs, dones = batch
    q_pred = q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target_net(next_obs).max(dim=1).values
        target = rewards + gamma * (1 - dones) * next_q
    return F.smooth_l1_loss(q_pred, target)


def update(q_net, target_net, optimizer, buffer, cfg: Config) -> float:
    loss = compute_loss(q_net, target_net, buffer.sample(cfg.batch_size), cfg.gamma)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
    optimizer.step()
    return loss.item()


def train(cfg: Config) -> QNetwork:
    set_seed(cfg.seed)
    env = make_env(cfg.env_id)
    obs_shape, n_actions = env.observation_space.shape, env.action_space.n
    q_net = QNetwork(obs_shape[0], n_actions).to(device)
    target_net = QNetwork(obs_shape[0], n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_size, obs_shape, device)

    obs, _ = env.reset(seed=cfg.seed)
    episode_return, returns, loss = 0.0, [], 0.0
    for step in range(cfg.total_steps):
        action = select_action(q_net, obs, epsilon_at(step, cfg), n_actions)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.add(obs, action, np.sign(reward), next_obs, terminated)
        obs = next_obs
        episode_return += reward
        if terminated or truncated:
            returns.append(episode_return)
            episode_return = 0.0
            obs, _ = env.reset()

        if step >= cfg.learning_starts and step % cfg.train_every == 0:
            loss = update(q_net, target_net, optimizer, buffer, cfg)
        if step % cfg.target_update_every == 0:
            target_net.load_state_dict(q_net.state_dict())
        if step % 10_000 == 0 and returns:
            print(
                f"step {step}  eps {epsilon_at(step, cfg):.3f}  "
                f"return {np.mean(returns[-10:]):.1f}  loss {loss:.4f}"
            )

    env.close()
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(q_net.state_dict(), "checkpoints/dqn_assault.pt")
    return q_net


def evaluate(q_net: QNetwork, cfg: Config, epsilon: float = 0.05) -> float:
    env = make_env(cfg.env_id)
    returns = []
    for i in range(cfg.eval_episodes):
        obs, _ = env.reset(seed=cfg.seed + 1000 + i)
        total, done = 0.0, False
        while not done:
            action = select_action(q_net, obs, epsilon, env.action_space.n)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns))


if __name__ == "__main__":
    q_net = train(cfg)
    print("eval return:", evaluate(q_net, cfg))
