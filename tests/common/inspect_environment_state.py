import pickle
from src.common.environment import make_pixel_environment


def main():
    env = make_pixel_environment()
    env.reset(seed=42)

    # Inspect the environment and its wrappers.
    current = env
    while True:
        print(f"\nWrapper: {type(current).__name__}")

        for name in [
            "obs_queue",
            "_elapsed_steps",
            "lives",
            "game_over",
            "_obs_buffer",
        ]:
            if hasattr(current, name):
                print(f"  {name}: available")

        if not hasattr(current, "env"):
            break

        current = current.env

    # Check Atari's state-saving methods.
    ale = env.unwrapped.ale

    print("\nAtari state methods:")
    for name in [
        "cloneState",
        "cloneSystemState",
        "restoreState",
        "restoreSystemState",
        "encodeState",
        "decodeState",
    ]:
        print(f"  {name}: {hasattr(ale, name)}")


    # Inspect the data types needed for recovery.
    state = ale.cloneSystemState()

    print("\nRecovery data types:")
    print("Atari state:", type(state).__name__)
    print("Frame queue:", type(env.obs_queue).__name__)
    print("Number of frames:", len(env.obs_queue))

    preprocessing = env.env
    print("Lives:", preprocessing.lives)
    print("Game over:", preprocessing.game_over)
    print("Elapsed steps:", preprocessing.env._elapsed_steps)

    # Check whether the Atari state can be saved and loaded.
    try:
        saved_state = pickle.dumps(state)
        restored_state = pickle.loads(saved_state)

        print("\nAtari state serialization: PASSED")
        print("Serialized size:", len(saved_state), "bytes")

        ale.restoreSystemState(restored_state)
        print("Atari state restoration: PASSED")

    except Exception as error:
        print("\nAtari state serialization/restoration: FAILED")
        print(type(error).__name__, str(error))


    env.close()


if __name__ == "__main__":
    main()