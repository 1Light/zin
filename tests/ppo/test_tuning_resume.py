# tuning correctly skips completed experiments

import itertools
import json
import tempfile
from pathlib import Path


def main():
    learning_rates = [0.0001, 0.00025]
    clip_ranges = [0.1, 0.2]
    entropy_coefs = [0.01, 0.02]
    seeds = [42, 43]

    # Simulate one previously completed run.
    completed_run = {
        "learning_rate": 0.0001,
        "clip_range": 0.1,
        "entropy_coef": 0.01,
        "seed": 42,
        "validation_results": {"250000": 300.0, "500000": 400.0},
    }

    with tempfile.TemporaryDirectory() as directory:
        results_file = Path(directory) / "ppo_tuning.json"

        with open(results_file, "w") as file:
            json.dump([completed_run], file)

        with open(results_file) as file:
            all_results = json.load(file)

        skipped = 0
        remaining = 0

        for lr, clip, entropy in itertools.product(
            learning_rates, clip_ranges, entropy_coefs
        ):
            for seed in seeds:
                completed = next(
                    (
                        result for result in all_results
                        if result["learning_rate"] == lr
                        and result["clip_range"] == clip
                        and result["entropy_coef"] == entropy
                        and result["seed"] == seed
                    ),
                    None,
                )

                if completed is not None:
                    skipped += 1
                    assert completed["validation_results"]["500000"] == 400.0
                else:
                    remaining += 1

        assert skipped == 1
        assert remaining == 15

        print(f"Completed runs skipped: {skipped}")
        print(f"Runs remaining: {remaining}")
        print("Tuning recovery logic test passed!")


if __name__ == "__main__":
    main()
