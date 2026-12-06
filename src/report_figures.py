import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis import ACTIONS, curves, load_runs, ppo_runs

OUT = Path("results/q_learning/report_figures")
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
STANDARD = "#222222"
SHORT = {"DQN, life loss as terminal": "Life-loss\nDQN"}
STYLE = {
    "SARSA": ("#8e44ad", ":"),
    "DQN": (SERIES[0], "-"),
    "Double DQN": (SERIES[1], "--"),
    "PPO": (SERIES[3], "-"),
    "DQN, life loss as terminal": (SERIES[4], (0, (5, 1, 1, 1))),
    "no target network": ("#d63031", "--"),
    "no pixels (RAM input)": (SERIES[2], "-."),
    "life loss as terminal": (SERIES[4], (0, (5, 1, 1, 1))),
}
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 1.6, "pdf.fonttype": 42,
})


def millions(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:g}M"))
    ax.set_xlabel("Training steps")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def seeds(runs, n):
    return {k: v for k, v in runs.items() if int(k.rsplit("seed", 1)[1]) < n}


def test_means(runs, key="final"):
    return np.array([np.mean([e["score"] for e in r[key]["episodes"]]) for r in runs.values()])


def episodes(runs):
    return [e for r in runs.values() for e in r["final"]["episodes"]]


def main_comparison(groups):
    fig, (ax_c, ax_t) = plt.subplots(1, 2, figsize=(5.5, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
    for i, (name, runs) in enumerate(groups.items()):
        color, ls = STYLE[name]
        steps, y = curves(runs)
        m, s = y.mean(0), y.std(0, ddof=1)
        ax_c.plot(steps, m, color=color, ls=ls, label=name)
        ax_c.fill_between(steps, m - s, m + s, color=color, alpha=0.15, lw=0)
        t = test_means(runs)
        ax_t.scatter(np.full(len(t), i) + np.linspace(-0.12, 0.12, len(t)), t, s=14, color=color, zorder=3)
        ax_t.errorbar(i + 0.28, t.mean(), yerr=t.std(ddof=1), fmt="o", color=STANDARD, ms=4, capsize=3, lw=1)
    millions(ax_c)
    ax_c.set_ylabel("Validation score")
    ax_c.set_title("Learning curves (mean ± std, 5 seeds)", fontsize=8)
    ax_c.legend(fontsize=6.5, loc="upper left")
    ax_t.set_xticks(range(len(groups)), [SHORT.get(n, n).replace(" DQN", "\nDQN") for n in groups])
    ax_t.set_ylabel("Test score")
    ax_t.set_title("Test score per training seed", fontsize=8)
    ax_t.grid(axis="x", visible=False)
    ax_t.tick_params(axis="x", labelsize=6.5)
    save(fig, "value_main_comparison")


def ablations(standard, variants):
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    for label, runs in variants.items():
        color, ls = STYLE[label]
        steps, y = curves(runs)
        ax.plot(steps, y.mean(0), color=color, ls=ls, label=f"{label}  ({test_means(runs).mean():.0f})")
    steps, y = curves(standard)
    ax.plot(steps, y.mean(0), color=STANDARD, lw=2.4, label=f"standard  ({test_means(standard).mean():.0f})", zorder=5)
    millions(ax)
    ax.set_ylabel("Validation score (mean of 3 seeds)")
    ax.set_title("DQN ablations (2M steps)", fontsize=9)
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5),
              title="variant  (mean test score)", title_fontsize=7.5, alignment="left")
    save(fig, "value_ablation_dqn")


def overestimation(groups):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(5.5, 2.3))
    for name, runs in groups.items():
        color, ls = STYLE[name]
        for i, r in enumerate(runs.values()):
            train = np.array(r["train"]["train"])
            ax_l.plot(train[:, 0], train[:, 2], color=color, ls=ls, lw=0.9, alpha=0.8, label=name if i == 0 else None)
        e = episodes(runs)
        ax_r.scatter([x["discounted_return_mean"] for x in e], [x["q_taken_mean"] for x in e], s=6, color=color, alpha=0.6, label=name)
    lim = [1.8, 7.2]
    ax_r.plot(lim, lim, color=STANDARD, ls=":", lw=1, label="Q = realized return")
    millions(ax_l)
    ax_l.set_ylabel("Mean Q on replay batch")
    ax_l.set_title("Q estimates during training", fontsize=8)
    ax_l.legend(fontsize=6.5, loc="upper left")
    ax_r.set_xlabel("Realized discounted return")
    ax_r.set_ylabel("Predicted Q")
    ax_r.set_title("Final agents, per test episode", fontsize=8)
    ax_r.legend(fontsize=6.5, loc="lower right")
    save(fig, "value_overestimation")


def error_analysis(groups):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(5.5, 2.3))
    for name, runs in groups.items():
        color, ls = STYLE[name]
        e = episodes(runs)
        share = [np.mean([x["life_lost_causes"][i] == "overheat" for x in e if len(x["life_lost_causes"]) > i]) for i in range(4)]
        ax_l.plot(range(1, 5), np.array(share) * 100, color=color, ls=ls, marker="o", ms=3, label=name)
        ax_r.scatter([x["length"] for x in e], [x["score"] for x in e], s=5, color=color, alpha=0.5, label=name)
    ax_l.set_xticks(range(1, 5))
    ax_l.set_xlabel("Life lost (1st to 4th)")
    ax_l.set_ylabel("Lost to overheating (%)")
    ax_l.set_ylim(50, 100)
    ax_l.set_title("Cause of death by life", fontsize=8)
    ax_l.legend(fontsize=6.5, loc="lower left")
    ax_r.set_xlabel("Episode length (agent steps)")
    ax_r.set_ylabel("Test score")
    ax_r.set_title("Score vs. survival", fontsize=8)
    save(fig, "value_error_analysis")


def death_anticipation(groups, before=30, after=15):
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    offsets = np.arange(-before, after + 1)
    for name, runs in groups.items():
        color, ls = STYLE[name]
        windows = []
        for e in episodes(runs):
            q, deaths = np.array(e["q_trace"]), [t // 10 for t in e["life_lost_steps"]]
            for prev, i, nxt in zip([-1] + deaths, deaths[:-1], deaths[1:]):
                w = np.full(len(offsets), np.nan)
                lo, hi = max(prev + 1, i - before), min(nxt, i + after, len(q) - 1)
                w[lo - i + before : hi - i + before + 1] = q[lo : hi + 1]
                windows.append(w)
        label = name.replace("DQN, life loss as terminal", "life-loss DQN")
        ax.plot(offsets * 10, np.nanmean(windows, axis=0), color=color, ls=ls, label=f"{label} ({len(windows)} deaths)")
    ax.axvline(0, color="#d63031", lw=1, ls=":")
    ax.text(14, 0.5, "life lost", color="#d63031", fontsize=7)
    ax.set_xlabel("Steps relative to losing a life")
    ax.set_ylabel("Predicted Q (mean)")
    ax.set_title("Q around non-final deaths", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 0.08))
    save(fig, "value_death_anticipation")


def actions(groups):
    fig, ax = plt.subplots(figsize=(5.5, 2.1))
    width = 0.8 / len(groups)
    for i, (name, runs) in enumerate(groups.items()):
        color, _ = STYLE[name]
        counts = np.sum([x["action_counts"] for x in episodes(runs)], axis=0)
        ax.bar(np.arange(len(ACTIONS)) + i * width, counts / counts.sum() * 100, width, color=color, label=name)
    ax.set_xticks(np.arange(len(ACTIONS)) + width * (len(groups) - 1) / 2, ACTIONS, fontsize=7)
    ax.set_ylabel("Share of actions (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=6.5, ncol=2)
    save(fig, "value_actions")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sarsa = load_runs(Path("results/sarsa"), json.loads(Path("results/sarsa/best_config.json").read_text())["prefix"])
    dqn, ddqn = load_runs(Path("results/dqn"), "dqn"), load_runs(Path("results/dqn"), "ddqn")
    lifeloss = load_runs(Path("results/dqn"), "dqn_lifeloss")
    main_comparison({"SARSA": sarsa, "DQN": dqn, "Double DQN": ddqn, "DQN, life loss as terminal": lifeloss, "PPO": ppo_runs()})
    ablations(seeds(dqn, 3), {
        "no target network": load_runs(Path("results/dqn"), "dqn_notarget"),
        "no pixels (RAM input)": load_runs(Path("results/dqn"), "dqn_ram"),
        "life loss as terminal": seeds(lifeloss, 3),
    })
    overestimation({"DQN": dqn, "Double DQN": ddqn})
    error_analysis({"SARSA": sarsa, "DQN": dqn, "Double DQN": ddqn, "DQN, life loss as terminal": lifeloss})
    death_anticipation({"DQN": dqn, "DQN, life loss as terminal": lifeloss})
    actions({"SARSA": sarsa, "DQN": dqn, "Double DQN": ddqn, "DQN, life loss as terminal": lifeloss})
