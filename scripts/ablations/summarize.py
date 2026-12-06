"""Collect the test scores of Imran's original DQN runs and of every ablation into one CSV.

usage (from the repo root): python scripts/ablations/summarize.py  ->  results/ablations/summary.csv
Rows: one per run. Columns: ablation, variant (formal / lifeloss), seed, test means of the final
checkpoint, the best-on-validation checkpoint and the final checkpoint without sticky actions,
training minutes, and the settings that differ between ablations.
"""
import csv
import json
from pathlib import Path

TESTS = {"test_final": "final", "test_best": "best", "test_final_sticky0": "final_sticky0.0"}
SETTINGS = ["train_every", "target_update_every", "learning_starts", "eps_start", "eps_end",
            "eps_decay_steps", "eps_fixed", "warmup_episodes", "total_steps", "lr", "buffer_size"]
SOURCES = {"imran_original": Path("results/dqn")} | {
    d.name: d for d in sorted(Path("results/ablations").iterdir()) if d.is_dir()}


def row(ablation, run_dir):
    name = run_dir.name  # dqn_seed3 or dqn_lifeloss_seed1
    cfg = json.loads((run_dir / "config.json").read_text())
    train = json.loads((run_dir / "train.json").read_text())
    r = dict(ablation=ablation, variant="lifeloss" if "lifeloss" in name else "formal",
             seed=int(name.rsplit("seed", 1)[1]), run_dir=str(run_dir))
    for col, kind in TESTS.items():
        f = run_dir / f"test_{kind}.json"
        r[col] = round(json.loads(f.read_text())["mean"], 2) if f.exists() else ""
    r["train_minutes"] = round(train["minutes"], 1) if "minutes" in train else ""
    # keys added later (eps_fixed, warmup_episodes) are missing in older configs: their defaults applied
    defaults = dict(eps_fixed=-1.0, warmup_episodes=0)
    r.update({k: cfg.get(k, defaults.get(k, "")) for k in SETTINGS})
    return r


rows = []
for ablation, root in SOURCES.items():
    for run_dir in sorted(root.glob("dqn_seed*")) + sorted(root.glob("dqn_lifeloss_seed*")):
        if (run_dir / "train.json").exists():
            rows.append(row(ablation, run_dir))

out = Path("results/ablations/summary.csv")
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} runs -> {out}")
for ablation in SOURCES:
    for variant in ("formal", "lifeloss"):
        sel = [r for r in rows if r["ablation"] == ablation and r["variant"] == variant and r["test_final"] != ""]
        if sel:
            m = lambda c: sum(r[c] for r in sel) / len(sel)
            print(f"  {ablation:16s} {variant:9s} n={len(sel)}  final {m('test_final'):7.1f}  "
                  f"best {m('test_best'):7.1f}  final_sticky0 {m('test_final_sticky0'):7.1f}")
