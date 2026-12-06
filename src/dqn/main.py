import argparse
import json
import random
import subprocess
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE"]
VALIDATION_SEEDS = range(1000, 1010)
TEST_SEEDS = range(9000, 9030)


@dataclass
class Config:
    env_id: str = "ALE/Assault-v5"
    seed: int = 0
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
    eps_fixed: float = -1.0  # >= 0: constant exploration rate, the eps_* schedule is ignored
    warmup_episodes: int = 0  # > 0: play this many episodes first to fill the buffer (not counted in total_steps)
    double: bool = False
    life_loss_terminal: bool = False
    ram: bool = False
    tag: str = ""
    eval_every: int = 100_000
    eval_epsilon: float = 0.01
    sticky: float = 0.25
    threads: int = 8
    out: str = "results/dqn"

    @property
    def name(self) -> str:
        return f"{'ddqn' if self.double else 'dqn'}{'_' + self.tag if self.tag else ''}_seed{self.seed}"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def make_env(
    env_id: str,
    frame_stack: int = 4,
    render_mode: str | None = None,
    sticky: float = 0.25,
    ram: bool = False,
):
    gym.register_envs(ale_py)
    if ram:
        env = gym.make(
            env_id,
            obs_type="ram",
            frameskip=4,
            repeat_action_probability=sticky,
            render_mode=render_mode,
            full_action_space=False,
        )
        return gym.wrappers.FrameStackObservation(env, stack_size=frame_stack)
    env = gym.make(
        env_id,
        frameskip=1,
        repeat_action_probability=sticky,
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
    def __init__(self, obs_shape: tuple, n_actions: int):
        super().__init__()
        if len(obs_shape) == 2:
            self.features = nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(obs_shape)), 512), nn.ReLU())
            n_features = 512
        else:
            conv1 = nn.Conv2d(obs_shape[0], 32, 8, 4)
            conv2 = nn.Conv2d(32, 64, 4, 2)
            conv3 = nn.Conv2d(64, 64, 3, 1)
            self.features = nn.Sequential(
                conv1, nn.ReLU(), conv2, nn.ReLU(), conv3, nn.ReLU(), nn.Flatten()
            )
            n_features = 3136
        self.head = nn.Sequential(
            nn.Linear(n_features, 512), nn.ReLU(), nn.Linear(512, n_actions)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        return self.head(self.features(x))


def git_commit() -> str:
    return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()


def epsilon_at(step: int, cfg: Config) -> float:
    if cfg.eps_fixed >= 0:
        return cfg.eps_fixed
    fraction = min(1.0, step / cfg.eps_decay_steps)
    eps = cfg.eps_start + fraction * (cfg.eps_end - cfg.eps_start)
    return eps


def q_values(q_net: QNetwork, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return q_net(torch.from_numpy(np.asarray(obs)).unsqueeze(0).to(device))[0].cpu().numpy()


def select_action(
    q_net: QNetwork, obs: np.ndarray, epsilon: float, n_actions: int
) -> int:
    if random.random() < epsilon:
        return random.randrange(n_actions)
    return int(q_values(q_net, obs).argmax())


def compute_loss(q_net, target_net, batch, gamma: float, double: bool) -> torch.Tensor:
    obs, actions, rewards, next_obs, dones = batch
    q_pred = q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        if double:
            next_actions = q_net(next_obs).argmax(dim=1, keepdim=True)
            next_q = target_net(next_obs).gather(1, next_actions).squeeze(1)
        else:
            next_q = target_net(next_obs).max(dim=1).values
        target = rewards + gamma * (1 - dones) * next_q
    return F.smooth_l1_loss(q_pred, target), q_pred.mean().item()


def update(q_net, target_net, optimizer, buffer, cfg: Config) -> tuple[float, float]:
    loss, q_mean = compute_loss(
        q_net, target_net, buffer.sample(cfg.batch_size), cfg.gamma, cfg.double
    )
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
    optimizer.step()
    return loss.item(), q_mean


def heat(env) -> int:
    return int((env.unwrapped.ale.getScreenRGB()[196, 60:].sum(axis=1) > 0).sum())


def play(q_net, cfg: Config, seed: int, epsilon: float, sticky: float, frames=None) -> dict:
    env = make_env(cfg.env_id, render_mode="rgb_array" if frames is not None else None, sticky=sticky, ram=cfg.ram)
    obs, info = env.reset(seed=seed)
    rng = random.Random(seed)
    lives, score, done, t = info["lives"], 0.0, False, 0
    actions, rewards, q_taken, q_max, life_lost, heats = [], [], [], [], [], []
    while not done:
        q = q_values(q_net, obs)
        action = rng.randrange(len(q)) if rng.random() < epsilon else int(q.argmax())
        obs, reward, terminated, truncated, info = env.step(action)
        if frames is not None:
            frames.append(env.render())
        actions.append(action)
        rewards.append(float(reward))
        q_taken.append(float(q[action]))
        q_max.append(float(q.max()))
        heats.append(heat(env))
        if info["lives"] < lives:
            life_lost.append(t)
        lives, score, done, t = info["lives"], score + reward, terminated or truncated, t + 1
    wave = int(env.unwrapped.ale.getRAM()[104]) + 1
    env.close()
    g, discounted = 0.0, []
    for r in reversed(rewards):
        g = np.sign(r) + cfg.gamma * g
        discounted.append(g)
    discounted = discounted[::-1]
    return {
        "seed": seed,
        "score": score,
        "length": t,
        "wave": wave,
        "truncated": bool(truncated),
        "action_counts": np.bincount(actions, minlength=len(ACTIONS)).tolist(),
        "life_lost_steps": life_lost,
        "life_lost_causes": [
            "overheat" if max(heats[max(prev + 1, t - 40) : t + 1]) >= 60 else "enemy"
            for prev, t in zip([-1] + life_lost, life_lost)
        ],
        "max_heat": max(heats),
        "q_taken_mean": float(np.mean(q_taken)),
        "q_max_mean": float(np.mean(q_max)),
        "discounted_return_mean": float(np.mean(discounted)),
        "q_trace": q_taken[::10],
        "return_trace": discounted[::10],
        "actions": actions,
        "rewards": rewards,
    }


def evaluate(q_net, cfg: Config, seeds=VALIDATION_SEEDS, epsilon=None, sticky=None) -> list[dict]:
    epsilon = cfg.eval_epsilon if epsilon is None else epsilon
    sticky = cfg.sticky if sticky is None else sticky
    return [play(q_net, cfg, s, epsilon, sticky) for s in seeds]


def load(path: str) -> tuple[QNetwork, Config]:
    ckpt = torch.load(path, map_location=device)
    cfg = Config(**ckpt["config"])
    q_net = QNetwork((4, 128) if cfg.ram else (4, 84, 84), len(ACTIONS)).to(device)
    q_net.load_state_dict(ckpt["model"])
    q_net.eval()
    return q_net, cfg


def train(cfg: Config) -> QNetwork:
    set_seed(cfg.seed)
    torch.set_num_threads(cfg.threads)
    out, ckpt_dir = Path(cfg.out) / cfg.name, Path("checkpoints") / "dqn"
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**asdict(cfg), "commit": git_commit()}, indent=2))

    env = make_env(cfg.env_id, sticky=cfg.sticky, ram=cfg.ram)
    obs_shape, n_actions = env.observation_space.shape, env.action_space.n
    q_net = QNetwork(obs_shape, n_actions).to(device)
    target_net = QNetwork(obs_shape, n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_size, obs_shape, device)
    save = lambda tag: torch.save(
        {"config": asdict(cfg), "model": q_net.state_dict()}, ckpt_dir / f"{cfg.name}_{tag}.pt"
    )

    obs, info = env.reset(seed=cfg.seed)
    lives = info["lives"]
    # warm-up: whole episodes with the untrained network and the step-0 exploration rate, no updates
    for _ in range(cfg.warmup_episodes):
        done = False
        while not done:
            action = select_action(q_net, obs, epsilon_at(0, cfg), n_actions)
            next_obs, reward, terminated, truncated, info = env.step(action)
            life_lost = cfg.life_loss_terminal and info["lives"] < lives
            buffer.add(obs, action, np.sign(reward), next_obs, terminated or life_lost)
            obs, lives, done = next_obs, info["lives"], terminated or truncated
        obs, info = env.reset()
        lives = info["lives"]
    if cfg.warmup_episodes:
        print(f"{cfg.name} warm-up: {cfg.warmup_episodes} episodes, {len(buffer)} transitions in the buffer", flush=True)
    episode_return, loss, q_mean, best, start = 0.0, 0.0, 0.0, -np.inf, time.time()
    log = {"episodes": [], "train": [], "validation": []}
    for step in range(1, cfg.total_steps + 1):
        action = select_action(q_net, obs, epsilon_at(step, cfg), n_actions)
        next_obs, reward, terminated, truncated, info = env.step(action)
        life_lost = cfg.life_loss_terminal and info["lives"] < lives
        buffer.add(obs, action, np.sign(reward), next_obs, terminated or life_lost)
        obs, lives = next_obs, info["lives"]
        episode_return += reward
        if terminated or truncated:
            log["episodes"].append([step, episode_return])
            episode_return = 0.0
            obs, info = env.reset()
            lives = info["lives"]

        if step >= cfg.learning_starts and step % cfg.train_every == 0:
            loss, q_mean = update(q_net, target_net, optimizer, buffer, cfg)
        if step % cfg.target_update_every == 0:
            target_net.load_state_dict(q_net.state_dict())
        if step % 10_000 == 0:
            recent = np.mean([r for _, r in log["episodes"][-10:]] or [0.0])
            log["train"].append([step, loss, q_mean, epsilon_at(step, cfg)])
            print(
                f"{cfg.name} step {step}  eps {epsilon_at(step, cfg):.3f}  return {recent:.1f}  "
                f"loss {loss:.4f}  q {q_mean:.3f}  sps {step / (time.time() - start):.0f}",
                flush=True,
            )
        if step % cfg.eval_every == 0:
            scores = [e["score"] for e in evaluate(q_net, cfg)]
            log["validation"].append([step, float(np.mean(scores)), scores])
            print(f"{cfg.name} step {step}  validation {np.mean(scores):.1f}", flush=True)
            if np.mean(scores) > best:
                best = np.mean(scores)
                save("best")
            (out / "train.json").write_text(json.dumps(log))

    env.close()
    save("final")
    log["minutes"] = (time.time() - start) / 60
    (out / "train.json").write_text(json.dumps(log))
    return q_net


def test(args):
    q_net, cfg = load(args.checkpoint)
    episodes = evaluate(q_net, cfg, TEST_SEEDS, sticky=args.sticky)
    for e in episodes:
        e.pop("actions"), e.pop("rewards")
    scores = [e["score"] for e in episodes]
    tag = Path(args.checkpoint).stem.removeprefix(cfg.name + "_") + ("" if args.sticky is None else f"_sticky{args.sticky}")
    path = Path(cfg.out) / cfg.name / f"test_{tag}.json"
    path.write_text(json.dumps({"checkpoint": args.checkpoint, "mean": float(np.mean(scores)), "episodes": episodes}))
    print(f"{cfg.name} {tag}: mean {np.mean(scores):.1f}  std {np.std(scores):.1f}  -> {path}")


def watch(args):
    q_net, cfg = load(args.checkpoint)
    frames = []
    episode = play(q_net, cfg, args.seed, cfg.eval_epsilon, cfg.sticky, frames)
    print(
        f"score {episode['score']:.0f}  length {episode['length']}  "
        f"lives lost at {list(zip(episode['life_lost_steps'], episode['life_lost_causes']))}  "
        f"actions {dict(zip(ACTIONS, episode['action_counts']))}"
    )
    if args.video:
        save_video(frames, args.video, args.start, args.end)
        print("saved", args.video)


def save_video(frames, path: str, start: int = 0, end: int | None = None, every: int = 2):
    from PIL import Image

    images = [Image.fromarray(f).resize((320, 420), Image.NEAREST) for f in frames[start:end:every]]
    images[0].save(path, save_all=True, append_images=images[1:], duration=33 * every, loop=0)


def parse():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    for f in fields(Config):
        if f.type is bool or f.type == "bool":
            train_parser.add_argument(f"--{f.name}", action="store_true")
        else:
            train_parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    test_parser = sub.add_parser("test")
    test_parser.add_argument("checkpoint")
    test_parser.add_argument("--sticky", type=float)
    watch_parser = sub.add_parser("watch")
    watch_parser.add_argument("checkpoint")
    watch_parser.add_argument("--seed", type=int, default=9000)
    watch_parser.add_argument("--video")
    watch_parser.add_argument("--start", type=int, default=0)
    watch_parser.add_argument("--end", type=int)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse()
    if args.command == "train":
        train(Config(**{f.name: getattr(args, f.name) for f in fields(Config)}))
    elif args.command == "test":
        test(args)
    else:
        watch(args)
