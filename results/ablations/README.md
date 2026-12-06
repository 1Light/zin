# DQN ablations on Imran's code

Code: `src/dqn/main.py` of the `imran-q-learning` branch, plus commit `ba087d1`, which adds two options that
are off by default (without them the code behaves exactly as before). The runs record this commit as `29fdb3a`
in `config.json`: the same commit before its message was edited, with identical code.

- `--eps_fixed E`: constant exploration rate E (the `eps_*` schedule is ignored)
- `--warmup_episodes N`: before training, play N whole episodes with the untrained network to fill the
  replay buffer; no updates, not counted in `total_steps`

Each ablation starts from Imran's selected configuration (`results/dqn/best_config.json`: lr 1e-4, batch 32,
buffer 100k, target update every 10k env steps, 2M env steps) and changes the settings listed below.
**No re-tuning**: the hyperparameters were tuned by Imran with `train_every=4`.
Seeds: formal runs 0-4, life-loss runs 0-2 (as in `results/dqn`). Every run is tested on seeds 9000-9029
(30 episodes, eps 0.01, sticky actions 0.25) with its final checkpoint, its best-on-validation checkpoint,
and its final checkpoint without sticky actions.

| ablation | directory | what changes vs. `results/dqn` |
|---|---|---|
| Imran original | `results/dqn/dqn_seed*`, `dqn_lifeloss_seed*` | baseline: eps 1.0 -> 0.01 over 250k env steps, learning starts at 50k env steps, one update every 4 env steps |
| our exploration | `our_exploration/` | exploration and warm-up protocol of our own DQN: eps fixed at 0.2, 100 warm-up episodes (46k-100k transitions, not counted in the 2M steps), `learning_starts 0`. Flags: `--eps_fixed 0.2 --warmup_episodes 100 --learning_starts 0` |
| train_every 1 | `train_every1/` | one gradient update per env step instead of every 4: `--train_every 1`. Schedules counted in env steps stay the same (learning start 50k, eps decay 250k, target sync every 10k env steps), so the update-to-data ratio is x4 **and** the target period in updates grows from 2.5k to 10k |

## Results (test mean over 30 episodes, averaged over seeds)

| ablation | variant | seeds | final | best | final, sticky 0 |
|---|---|---|---|---|---|
| Imran original | formal | 5 | 927.4 | 977.0 | 934.9 |
| Imran original | life loss | 3 | 1387.8 | 1868.3 | 1318.1 |
| our exploration | formal | 5 | 853.3 | 984.3 | 863.7 |
| our exploration | life loss | 3 | 1736.8 | 1961.4 | 1884.0 |
| train_every 1 | formal | 5 | 717.0 | 694.1 | 702.4 |
| train_every 1 | life loss | 3 | 1062.8 | 1166.1 | 1016.6 |

Per-run numbers and settings: `summary.csv` (rebuild with `python scripts/ablations/summarize.py`).

## Files per run

`<ablation>/<dqn_seedN | dqn_lifeloss_seedN>/`

- `config.json`: every setting of the run, plus the git commit
- `train.json`: learning curves. `episodes`: [env step, episode return]; `train`: [env step, loss, mean Q, eps]
  every 10k steps; `validation`: [env step, mean, 10 scores on seeds 1000-1009] every 100k steps; `minutes`
- `test_final.json`, `test_best.json`, `test_final_sticky0.0.json`: 30 test episodes each (score, length,
  wave, lives lost and their cause, action counts, Q-value traces), and their mean

## Notes

- The run names inside the files (`name`, `tag`, checkpoint paths) are those used when training:
  `dqn_oureps_seedN` / `dqn_lifeloss_oureps_seedN`, and `dqn_oureps_b_seed4` for formal seed 4. The first
  seed-4 run landed on a slow node and was cancelled. The rerun has the same seed and settings, and only its
  tag differs.
- In `train_every1/` the run names are `dqn_te1_seedN` / `dqn_lifeloss_te1_seedN`. Life-loss seed 0 was
  trained twice with the same seed, settings and commit: the first job was restarted by the scheduler on a
  slow node, so the results here come from the second copy, which finished first.
- `config.json` of `our_exploration/dqn_seed0` and `dqn_seed1` has an empty `commit` (git failed once when two
  jobs started at the same moment). Both ran commit `29fdb3a` (now `ba087d1`), like the other runs.
- Checkpoints (`checkpoints/dqn/*.pt`) and text logs are not in the repository.

## Reproduce

From the repo root, one run per GPU (`scripts/ablations/run.py` calls `train` / `test` of `src.dqn.main`):

```
# our exploration
scripts/ablations/job_our_exploration.sh $PWD <venv> <seed> oureps
scripts/ablations/job_our_exploration.sh $PWD <venv> <seed> lifeloss_oureps --life_loss_terminal
# train_every 1
scripts/ablations/job.sh $PWD <venv> <seed> te1 results/dqn_te1 --train_every 1
scripts/ablations/job.sh $PWD <venv> <seed> lifeloss_te1 results/dqn_te1 --train_every 1 --life_loss_terminal
```

These scripts train into `results/dqn_oureps` / `results/dqn_te1`. The directories here are those results,
renamed to `dqn_seedN` / `dqn_lifeloss_seedN`.
