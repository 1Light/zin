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

from src.dqn.main import heat, save_video

ACTIONS = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE"]
VALIDATION_SEEDS = range(1000, 1010)
TEST_SEEDS = range(9000, 9030)


@dataclass
class Config:
    env_id: str = "ALE/Assault-v5"
    seed: int = 0
    total_steps: int = 2_000_000
    features: str = "bits"
    gamma: float = 0.99
    lr: float = 0.01
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_steps: int = 250_000
    eval_every: int = 100_000
    eval_epsilon: float = 0.01
    sticky: float = 0.25
    out: str = "results/sarsa"

    @property
    def name(self) -> str:
        return f"sarsa_{self.features}_lr{self.lr:g}_eps{self.eps_decay_steps}_g{self.gamma:g}_seed{self.seed}"


def make_env(env_id: str, render_mode: str | None = None, sticky: float = 0.25):
    gym.register_envs(ale_py)
    return gym.make(
        env_id,
        obs_type="ram",
        frameskip=4,
        repeat_action_probability=sticky,
        render_mode=render_mode,
        full_action_space=False,
    )


def featurize(ram: np.ndarray, prev: np.ndarray, kind: str) -> np.ndarray:
    if kind == "bytes":
        x = ram / 255.0
    elif kind == "bits":
        x = np.unpackbits(ram)
    elif kind == "deltas":
        x = np.concatenate([ram / 255.0, (ram.astype(np.float32) - prev) / 255.0])
    return np.append(x, 1.0).astype(np.float32)


class LinearQ:
    def __init__(self, n_features: int, n_actions: int):
        self.w = np.zeros((n_actions, n_features), dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.w @ x

    def update(self, x, action, reward, next_x, next_action, done, gamma, lr) -> float:
        target = reward + gamma * (1 - done) * self(next_x)[next_action]
        delta = target - self(x)[action]
        self.w[action] += lr * delta * x / (x @ x)
        return delta


def git_commit() -> str:
    return subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()


def epsilon_at(step: int, cfg: Config) -> float:
    fraction = min(1.0, step / cfg.eps_decay_steps)
    return cfg.eps_start + fraction * (cfg.eps_end - cfg.eps_start)


def select_action(q: LinearQ, x: np.ndarray, epsilon: float, rng=random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(len(q.w))
    return int(q(x).argmax())


def play(q: LinearQ, cfg: Config, seed: int, epsilon: float, sticky: float, frames=None) -> dict:
    env = make_env(cfg.env_id, render_mode="rgb_array" if frames is not None else None, sticky=sticky)
    ram, info = env.reset(seed=seed)
    rng, prev = random.Random(seed), ram.astype(np.float32)
    lives, score, done, t, actions, life_lost, q_max, heats = info["lives"], 0.0, False, 0, [], [], [], []
    while not done:
        x = featurize(ram, prev, cfg.features)
        action = select_action(q, x, epsilon, rng)
        q_max.append(float(q(x).max()))
        prev = ram.astype(np.float32)
        ram, reward, terminated, truncated, info = env.step(action)
        if frames is not None:
            frames.append(env.render())
        actions.append(action)
        heats.append(heat(env))
        if info["lives"] < lives:
            life_lost.append(t)
        lives, score, done, t = info["lives"], score + reward, terminated or truncated, t + 1
    wave = int(env.unwrapped.ale.getRAM()[104]) + 1
    env.close()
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
        "q_max_mean": float(np.mean(q_max)),
    }


def evaluate(q: LinearQ, cfg: Config, seeds=VALIDATION_SEEDS, epsilon=None, sticky=None) -> list[dict]:
    epsilon = cfg.eval_epsilon if epsilon is None else epsilon
    sticky = cfg.sticky if sticky is None else sticky
    return [play(q, cfg, s, epsilon, sticky) for s in seeds]


def load(path: str) -> tuple[LinearQ, Config]:
    data = np.load(path, allow_pickle=True)
    cfg = Config(**json.loads(str(data["config"])))
    q = LinearQ(*data["w"].shape[::-1])
    q.w = data["w"]
    return q, cfg


def train(cfg: Config) -> LinearQ:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    out, ckpt_dir = Path(cfg.out) / cfg.name, Path("checkpoints") / "sarsa"
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**asdict(cfg), "commit": git_commit()}, indent=2))
    save = lambda tag: np.savez(ckpt_dir / f"{cfg.name}_{tag}.npz", w=q.w, config=json.dumps(asdict(cfg)))

    env = make_env(cfg.env_id, sticky=cfg.sticky)
    ram, _ = env.reset(seed=cfg.seed)
    prev = ram.astype(np.float32)
    x = featurize(ram, prev, cfg.features)
    q = LinearQ(len(x), env.action_space.n)
    action = select_action(q, x, epsilon_at(0, cfg))
    episode_return, deltas, best, start = 0.0, [], -np.inf, time.time()
    log = {"episodes": [], "train": [], "validation": []}
    for step in range(1, cfg.total_steps + 1):
        prev = ram.astype(np.float32)
        ram, reward, terminated, truncated, _ = env.step(action)
        next_x = featurize(ram, prev, cfg.features)
        next_action = select_action(q, next_x, epsilon_at(step, cfg))
        deltas.append(q.update(x, action, np.sign(reward), next_x, next_action, terminated, cfg.gamma, cfg.lr))
        x, action = next_x, next_action
        episode_return += reward
        if terminated or truncated:
            log["episodes"].append([step, episode_return])
            episode_return = 0.0
            ram, _ = env.reset()
            prev = ram.astype(np.float32)
            x = featurize(ram, prev, cfg.features)
            action = select_action(q, x, epsilon_at(step, cfg))

        if step % 10_000 == 0:
            recent = np.mean([r for _, r in log["episodes"][-10:]] or [0.0])
            td = float(np.mean(np.abs(deltas)))
            log["train"].append([step, td, float(np.abs(q.w).max()), epsilon_at(step, cfg)])
            deltas = []
            print(
                f"{cfg.name} step {step}  eps {epsilon_at(step, cfg):.3f}  return {recent:.1f}  "
                f"|td| {td:.4f}  sps {step / (time.time() - start):.0f}",
                flush=True,
            )
        if step % cfg.eval_every == 0:
            scores = [e["score"] for e in evaluate(q, cfg)]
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
    return q


def test(args):
    q, cfg = load(args.checkpoint)
    episodes = evaluate(q, cfg, TEST_SEEDS, sticky=args.sticky)
    scores = [e["score"] for e in episodes]
    tag = Path(args.checkpoint).stem.removeprefix(cfg.name + "_") + ("" if args.sticky is None else f"_sticky{args.sticky}")
    path = Path(cfg.out) / cfg.name / f"test_{tag}.json"
    path.write_text(json.dumps({"checkpoint": args.checkpoint, "mean": float(np.mean(scores)), "episodes": episodes}))
    print(f"{cfg.name} {tag}: mean {np.mean(scores):.1f}  std {np.std(scores):.1f}  -> {path}")


def inspect(args):
    q, cfg = load(args.checkpoint)
    w = q.w[:, :-1]
    if cfg.features == "deltas":
        w = w[:, :128] + w[:, 128:]
    elif cfg.features == "bits":
        w = w.reshape(len(ACTIONS), 128, 8).sum(axis=2)
    importance = np.abs(w).sum(axis=0)
    for i in np.argsort(importance)[::-1][: args.top]:
        best = ACTIONS[int(w[:, i].argmax())]
        print(f"ram[{i:3d}]  |w| {importance[i]:.3f}  favours {best}")


def watch(args):
    q, cfg = load(args.checkpoint)
    frames = []
    episode = play(q, cfg, args.seed, cfg.eval_epsilon, cfg.sticky, frames)
    print(
        f"score {episode['score']:.0f}  length {episode['length']}  "
        f"lives lost at {list(zip(episode['life_lost_steps'], episode['life_lost_causes']))}  "
        f"actions {dict(zip(ACTIONS, episode['action_counts']))}"
    )
    if args.video:
        save_video(frames, args.video, args.start, args.end)
        print("saved", args.video)


def parse():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    for f in fields(Config):
        train_parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    test_parser = sub.add_parser("test")
    test_parser.add_argument("checkpoint")
    test_parser.add_argument("--sticky", type=float)
    inspect_parser = sub.add_parser("inspect")
    inspect_parser.add_argument("checkpoint")
    inspect_parser.add_argument("--top", type=int, default=15)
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
    else:
        {"test": test, "inspect": inspect, "watch": watch}[args.command](args)
