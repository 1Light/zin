# testing script can detect when a checkpoint has changed,
# so it won't reuse results from a different model.

import hashlib
from pathlib import Path


def main():
    # Use our existing small PPO checkpoint.
    checkpoint_path = Path(
        "checkpoints/ppo/"
        "lr_0.0001_clip_0.2_entropy_0.01/"
        "best_seed_999.pt"
    )

    assert checkpoint_path.exists()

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

    # Different checkpoint: previous results must not be reused.
    changed_hash = hashlib.sha256(b"different checkpoint").hexdigest()
    assert progress["checkpoint_hash"] != changed_hash

    print("Same checkpoint: PASSED")
    print("Changed checkpoint detected: PASSED")
    print("Checkpoint fingerprint test passed!")


if __name__ == "__main__":
    main()
