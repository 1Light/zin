import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACTIONS = ["NOOP", "FIRE", "UP", "RIGHT", "LEFT", "RIGHTFIRE", "LEFTFIRE"]
RANDOM, HUMAN = 222.4, 1496.0
OUT = Path("results/q_learning")
COLORS = {"random": "#9aa0a6", "sarsa": "#e8a33d", "dqn": "#3b6fd8", "ddqn": "#2a9d6f", "ppo": "#b0479b", "notarget": "#d1495b", "lifeloss": "#7a5195", "ram": "#e07b39"}


def bootstrap_ci(values, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def hierarchical_ci(runs, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    runs = [np.asarray(r, dtype=float) for r in runs]
    means = [np.mean([rng.choice(runs[i], len(runs[i])).mean() for i in rng.integers(len(runs), size=len(runs))]) for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def iqm(values):
    values = np.sort(np.asarray(values, dtype=float))
    k = len(values) // 4
    return float(values[k : len(values) - k].mean())


def summarize(run_scores: dict[str, list[float]]) -> dict:
    seed_means = [float(np.mean(s)) for s in run_scores.values()]
    pooled = [x for s in run_scores.values() for x in s]
    lo, hi = hierarchical_ci(list(run_scores.values())) if len(seed_means) > 1 else bootstrap_ci(pooled)
    mean = float(np.mean(seed_means))
    return {
        "mean": mean,
        "ci95": [lo, hi],
        "iqm": iqm(pooled),
        "median": float(np.median(pooled)),
        "std_across_seeds": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
        "human_normalized": (mean - RANDOM) / (HUMAN - RANDOM),
        "seed_means": dict(zip(run_scores, seed_means)),
        "episodes": len(pooled),
    }


def load_runs(root: Path, prefix: str) -> dict[str, dict]:
    runs = {}
    for d in sorted(root.glob(f"{prefix}_seed*")):
        runs[d.name] = {"train": json.loads((d / "train.json").read_text())}
        for f in d.glob("test_*.json"):
            runs[d.name][f.stem.removeprefix("test_")] = json.loads(f.read_text())
    return runs


def ppo_runs() -> dict:
    tests = json.loads(Path("results/ppo/testing/ppo_test_results.json").read_text())
    runs = {}
    for seed, t in tests.items():
        if not isinstance(t, dict) or "scores" not in t:
            continue
        curve = json.loads(Path(f"results/ppo/validation/ppo_final_seed_{seed}.json").read_text())
        runs[f"ppo_seed{seed}"] = {
            "validation": [[int(k), v] for k, v in curve.items()],
            "final": {"episodes": [{"score": s} for s in t["scores"]]},
        }
    return runs


def curves(runs: dict) -> tuple[np.ndarray, np.ndarray]:
    validation = [r.get("validation") or r["train"]["validation"] for r in runs.values()]
    steps = np.array([v[0] for v in validation[0]])
    values = np.array([[v[1] for v in val[: len(steps)]] for val in validation])
    return steps, values


def auc(runs: dict) -> np.ndarray:
    steps, values = curves(runs)
    return np.trapezoid(values, steps, axis=1) / (steps[-1] - steps[0])


def plot_curves(groups: dict, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, runs in groups.items():
        steps, values = curves(runs)
        mean = values.mean(axis=0)
        ax.plot(steps / 1e6, mean, label=name, color=COLORS[name.split()[-1]], lw=2)
        ax.fill_between(steps / 1e6, values.min(axis=0), values.max(axis=0), color=COLORS[name.split()[-1]], alpha=0.15)
    ax.axhline(RANDOM, color="gray", ls=":", lw=1, label="random (Mnih 2015)")
    ax.axhline(HUMAN, color="black", ls=":", lw=1, label="human (Mnih 2015)")
    ax.set_xlabel("agent steps (millions)")
    ax.set_ylabel("validation score (seeds 1000-1009)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scores(table: dict, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, s) in enumerate(table.items()):
        color = COLORS[name.split()[0]]
        ax.bar(i, s["mean"], color=color, alpha=0.8)
        ax.errorbar(i, s["mean"], yerr=[[s["mean"] - s["ci95"][0]], [s["ci95"][1] - s["mean"]]], color="black", capsize=4)
        ax.scatter([i] * len(s["seed_means"]), list(s["seed_means"].values()), color="black", s=10, zorder=3)
    ax.set_xticks(range(len(table)), list(table), fontsize=8)
    ax.axhline(HUMAN, color="black", ls=":", lw=1)
    ax.set_ylabel("test score (seeds 9000-9029)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overestimation(groups: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, runs in groups.items():
        color = COLORS[name]
        for r in runs.values():
            train = np.array(r["train"]["train"])
            axes[0].plot(train[:, 0] / 1e6, train[:, 2], color=color, alpha=0.5, lw=1)
            e = r["final"]["episodes"]
            axes[1].scatter([x["discounted_return_mean"] for x in e], [x["q_taken_mean"] for x in e], color=color, s=8, alpha=0.6)
        axes[0].plot([], [], color=color, label=name)
        axes[1].scatter([], [], color=color, label=name)
    lim = axes[1].get_xlim()
    axes[1].plot(lim, lim, color="black", ls=":", lw=1, label="Q = realized return")
    axes[0].set(xlabel="agent steps (millions)", ylabel="mean Q(s,a) on replay batch", title="Q estimates during training")
    axes[1].set(xlabel="realized discounted clipped return", ylabel="predicted Q(s,a)", title="Per test episode (final agents)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_actions(groups: dict, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(groups)
    for i, (name, runs) in enumerate(groups.items()):
        counts = np.sum([e["action_counts"] for r in runs.values() for e in r["final"]["episodes"]], axis=0)
        ax.bar(np.arange(len(ACTIONS)) + i * width, counts / counts.sum(), width, label=name, color=COLORS[name])
    ax.set_xticks(np.arange(len(ACTIONS)) + width * (len(groups) - 1) / 2, ACTIONS)
    ax.set_ylabel("fraction of actions (test episodes)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(groups: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, runs in groups.items():
        e = [x for r in runs.values() for x in r["final"]["episodes"]]
        axes[0].scatter([x["length"] for x in e], [x["score"] for x in e], s=8, alpha=0.6, color=COLORS[name], label=name)
        if "life_lost_causes" in e[0]:
            causes = [c for x in e for c in x["life_lost_causes"]]
            heat = [x for x in causes if x == "overheat"]
            axes[1].bar(name, len(heat) / max(len(causes), 1), color=COLORS[name])
    axes[0].set(xlabel="episode length (agent steps)", ylabel="score", title="Score vs. survival")
    axes[1].set(ylabel="share of lives lost to overheating", title="Cause of death")
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def select(root: str, out: str):
    rows, configs = {}, {}
    for d in sorted(Path(root).glob("*_seed*")):
        val = json.loads((d / "train.json").read_text())["validation"]
        key = d.name.rsplit("_seed", 1)[0]
        rows.setdefault(key, []).append(float(np.mean([v[1] for v in val[-3:]])))
        configs[key] = {k: v for k, v in json.loads((d / "config.json").read_text()).items() if k not in ("seed", "commit")}
    table = {k: {"score": float(np.mean(v)), "seeds": v} for k, v in sorted(rows.items(), key=lambda kv: -np.mean(kv[1]))}
    best = next(iter(table))
    result = {"prefix": best, "config": configs[best], "tuning": table}
    Path(out).write_text(json.dumps(result, indent=2))
    for k, v in table.items():
        print(f"{k:45s} {v['score']:7.1f}  {np.round(v['seeds'], 1).tolist()}")
    return result


def random_baseline():
    import random

    from src.sarsa.main import TEST_SEEDS, Config, make_env

    scores = []
    for seed in TEST_SEEDS:
        env, rng = make_env(Config().env_id), random.Random(seed)
        env.reset(seed=seed)
        score, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(rng.randrange(env.action_space.n))
            score, done = score + reward, terminated or truncated
        scores.append(score)
    (OUT / "random_test.json").write_text(json.dumps({"mean": float(np.mean(scores)), "scores": scores}))
    return scores


def paired_diff(a: dict, b: dict) -> dict:
    seeds = sorted(set(a) & set(b))
    diffs = [b[k] - a[k] for k in seeds]
    lo, hi = bootstrap_ci(diffs)
    return {"mean": float(np.mean(diffs)), "ci95": [lo, hi], "per_seed": dict(zip(seeds, diffs))}


def seed_scores(runs: dict, key: str = "final") -> dict:
    return {k.rsplit("_", 1)[1]: float(np.mean([e["score"] for e in r[key]["episodes"]])) for k, r in runs.items()}


def episode_stats(runs: dict) -> dict:
    e = [x for r in runs.values() for x in r["final"]["episodes"]]
    causes = [c for x in e for c in x.get("life_lost_causes", [])]
    waves = [x["wave"] for x in e if "wave" in x]
    out = {
        "mean_length": float(np.mean([x["length"] for x in e])),
        "mean_wave": float(np.mean(waves)) if waves else None,
        "wave_counts": {int(w): waves.count(w) for w in sorted(set(waves))},
        "life_lost_causes": {c: causes.count(c) for c in sorted(set(causes))},
    }
    if "q_taken_mean" in e[0]:
        out["q_pred"] = float(np.mean([x["q_taken_mean"] for x in e]))
        out["q_realized"] = float(np.mean([x["discounted_return_mean"] for x in e]))
        out["overestimation"] = out["q_pred"] - out["q_realized"]
    return out


def runs_csv(path: Path):
    import csv

    rows = []
    for d in sorted(list(Path("results/sarsa").rglob("*_seed*")) + list(Path("results/dqn").rglob("*_seed*"))):
        if not (d / "train.json").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        train = json.loads((d / "train.json").read_text())
        val = [v[1] for v in train["validation"]]
        test = {f.stem.removeprefix("test_"): json.loads(f.read_text())["mean"] for f in d.glob("test_*.json")}
        rows.append({
            "group": str(d.parent),
            "run": d.name,
            "seed": cfg["seed"],
            "commit": cfg.get("commit", "trained before the first commit (same algorithm)"),
            "total_steps": cfg["total_steps"],
            "config": json.dumps({k: v for k, v in cfg.items() if k not in ("seed", "commit", "out", "env_id")}),
            "val_last": val[-1] if val else "",
            "val_best": max(val) if val else "",
            "val_auc": float(np.mean(val)) if val else "",
            "test_final": test.get("final", ""),
            "test_best": test.get("best", ""),
            "test_final_sticky0": test.get("final_sticky0.0", ""),
            "minutes": round(train.get("minutes", 0), 1),
        })
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_waves(groups: dict, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, runs in groups.items():
        e = [x for r in runs.values() for x in r["final"]["episodes"]]
        jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(e))
        ax.scatter(np.array([x["wave"] for x in e]) + jitter, [x["score"] for x in e], s=8, alpha=0.5, color=COLORS[name], label=name)
    ax.set(xlabel="wave reached (ram[104] + 1)", ylabel="test score")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "random_test.json").exists():
        random_baseline()
    sarsa_best = json.loads(Path("results/sarsa/best_config.json").read_text())
    tuned = "_tuned" if Path("results/dqn/dqn_tuned_seed0").exists() else ""
    groups = {
        "sarsa": load_runs(Path("results/sarsa"), sarsa_best["prefix"]),
        "dqn": load_runs(Path("results/dqn"), f"dqn{tuned}"),
        "ddqn": load_runs(Path("results/dqn"), f"ddqn{tuned}"),
        "lifeloss": load_runs(Path("results/dqn"), "dqn_lifeloss"),
    }
    ablations = {
        name: load_runs(Path("results/dqn"), f"dqn_{name}")
        for name in ["notarget", "lifeloss", "ram"]
        if list(Path("results/dqn").glob(f"dqn_{name}_seed*/test_final.json"))
    }
    ppo = ppo_runs()
    random_scores = json.loads((OUT / "random_test.json").read_text())["scores"]

    table = {"random": summarize({"random": random_scores})}
    for name, runs in groups.items():
        table[name] = summarize({k: [e["score"] for e in r["final"]["episodes"]] for k, r in runs.items()})
        table[name]["auc"] = float(auc(runs).mean())
        table[name]["train_minutes"] = float(np.mean([r["train"]["minutes"] for r in runs.values()]))
        table[name].update(episode_stats(runs))
        table[f"{name} best-ckpt"] = summarize({k: [e["score"] for e in r["best"]["episodes"]] for k, r in runs.items()})
        table[f"{name} sticky=0"] = summarize({k: [e["score"] for e in r["final_sticky0.0"]["episodes"]] for k, r in runs.items()})
    table["ppo (best-ckpt, greedy)"] = summarize({k: [e["score"] for e in r["final"]["episodes"]] for k, r in ppo.items()})
    table["ppo (best-ckpt, greedy)"]["auc"] = float(auc(ppo).mean())

    comparisons = {}
    for name in ["ddqn", "lifeloss"]:
        comparisons[f"{name} - dqn (final)"] = paired_diff(seed_scores(groups["dqn"]), seed_scores(groups[name]))
        comparisons[f"{name} - dqn (best-ckpt)"] = paired_diff(seed_scores(groups["dqn"], "best"), seed_scores(groups[name], "best"))
        comparisons[f"{name} - dqn (validation AUC)"] = paired_diff(
            {k.rsplit("_", 1)[1]: v for k, v in zip(groups["dqn"], auc(groups["dqn"]))},
            {k.rsplit("_", 1)[1]: v for k, v in zip(groups[name], auc(groups[name]))},
        )
    for name in groups:
        sticky = {k.rsplit("_", 1)[1]: float(np.mean([e["score"] for e in r["final_sticky0.0"]["episodes"]])) for k, r in groups[name].items()}
        comparisons[f"{name}: sticky 0 - sticky 0.25"] = paired_diff(seed_scores(groups[name]), sticky)
    for name, runs in ablations.items():
        table[f"dqn ablation: {name}"] = summarize({k: [e["score"] for e in r["final"]["episodes"]] for k, r in runs.items()})
        table[f"dqn ablation: {name}"]["auc"] = float(auc(runs).mean())
        table[f"dqn ablation: {name}"].update(episode_stats(runs))
        comparisons[f"ablation {name} - dqn"] = paired_diff(seed_scores(groups["dqn"]), seed_scores(runs))

    (OUT / "summary.json").write_text(json.dumps({"table": table, "comparisons": comparisons}, indent=2))
    runs_csv(OUT / "runs.csv")
    plot_curves({**groups, "ppo": ppo}, OUT / "learning_curves.png")
    plot_scores({k: table[k] for k in ["random", "sarsa", "dqn", "ddqn", "lifeloss", "ppo (best-ckpt, greedy)"]}, OUT / "test_scores.png")
    plot_overestimation({"dqn": groups["dqn"], "ddqn": groups["ddqn"]}, OUT / "overestimation.png")
    plot_actions(groups, OUT / "action_distribution.png")
    plot_errors({"dqn": groups["dqn"], "ddqn": groups["ddqn"], "lifeloss": groups["lifeloss"]}, OUT / "error_analysis.png")
    plot_waves(groups, OUT / "score_by_wave.png")
    if ablations:
        plot_curves({"dqn": groups["dqn"], **{f"dqn {k}": v for k, v in ablations.items()}}, OUT / "ablation_curves.png")
    for k, s in table.items():
        print(f"{k:28s} mean {s['mean']:7.1f}  CI [{s['ci95'][0]:.0f}, {s['ci95'][1]:.0f}]  IQM {s['iqm']:7.1f}  HNS {s['human_normalized']:.2f}")
    for k, c in comparisons.items():
        print(f"{k:32s} diff {c['mean']:7.1f}  CI [{c['ci95'][0]:.0f}, {c['ci95'][1]:.0f}]")


if __name__ == "__main__":
    import sys

    select(*sys.argv[2:]) if sys.argv[1:2] == ["select"] else main()
