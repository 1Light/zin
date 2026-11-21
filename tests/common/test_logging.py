import sys
import tempfile
from pathlib import Path

from src.common.logging import setup_logging


def main():
    with tempfile.TemporaryDirectory() as directory:
        original_hook = sys.excepthook

        try:
            logger = setup_logging(
                algorithm="test",
                experiment="logging_test",
                output_dir=directory,
            )

            # Test normal logging.
            logger.info("Normal logging test passed!")

            # Simulate an unexpected error.
            try:
                raise ValueError("Test exception")
            except ValueError:
                sys.excepthook(*sys.exc_info())

            # Verify the log file contains both messages.
            log_files = list(Path(directory).glob("logging_test_*.log"))
            assert len(log_files) == 1

            content = log_files[0].read_text()

            assert "Normal logging test passed!" in content
            assert "ValueError: Test exception" in content
            assert "Traceback (most recent call last)" in content

            print("\nAll logging tests passed!")

        finally:
            sys.excepthook = original_hook

            # Close the file handler before deleting the temporary directory.
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()


if __name__ == "__main__":
    main()