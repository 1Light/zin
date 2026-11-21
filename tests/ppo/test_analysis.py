import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts.ppo.analyze_ppo import main


def test_analysis():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        testing_dir = root / "results/ppo/testing"
        validation_dir = root / "results/ppo/validation"
        testing_dir.mkdir(parents=True)
        validation_dir.mkdir(parents=True)

        # Create synthetic test results for five training seeds.
        test_results = {}

        for seed in range(100, 105):
            scores = [float(300 + seed - 100 + i * 10) for i in range(30)]

            test_results[str(seed)] = {
                "mean_score": sum(scores) / len(scores),
                "scores": scores,
                "checkpoint_step": 2_000_000,
            }

            # Create 20 synthetic validation scores.
            history = {
                str(step): float(200 + step / 10_000 + seed - 100)
                for step in range(100_000, 2_000_001, 100_000)
            }

            with open(validation_dir / f"ppo_final_seed_{seed}.json", "w") as file:
                json.dump(history, file)

        with open(testing_dir / "ppo_test_results.json", "w") as file:
            json.dump(test_results, file)

        # Run analysis using the temporary synthetic results.
        with patch("os.getcwd", return_value=str(root)):
            import os
            original_directory = os.getcwd()
            try:
                os.chdir(root)
                main()
            finally:
                os.chdir(original_directory)

        assert (root / "results/ppo/figures/ppo_test_scores.png").exists()
        assert (root / "results/ppo/figures/ppo_learning_curves.png").exists()

        print("PPO analysis test passed!")


if __name__ == "__main__":
    test_analysis()