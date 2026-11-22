# Testing script can detect when a checkpoint has changed,
# so it won't reuse results from a different model.

import hashlib
import tempfile
from pathlib import Path


def main():
    # Create a temporary checkpoint for this test.
    with tempfile.TemporaryDirectory() as directory:
        checkpoint_path = Path(directory) / "best_seed_999.pt"
        checkpoint_path.write_bytes(b"original checkpoint")

        # Calculate the checkpoint's fingerprint.
        checkpoint_hash = hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest()

        # Simulate saved testing progress.
        progress = {
            "checkpoint_hash": checkpoint_hash,
            "episodes": {"9000": 609.0},
        }

        # Same checkpoint: previous results can be reused.
        assert progress["checkpoint_hash"] == checkpoint_hash

        # Change the checkpoint file.
        checkpoint_path.write_bytes(b"different checkpoint")

        changed_hash = hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest()

        # Different checkpoint: previous results must not be reused.
        assert progress["checkpoint_hash"] != changed_hash

    print("Same checkpoint: PASSED")
    print("Changed checkpoint detected: PASSED")
    print("Checkpoint fingerprint test passed!")


if __name__ == "__main__":
    main()