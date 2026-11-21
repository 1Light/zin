import logging
import sys
from datetime import datetime
from pathlib import Path


def setup_logging(algorithm, experiment, output_dir):
    # Create the log directory if it doesn't exist.
    log_dir = Path(output_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create a unique timestamped log file for this execution.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"{experiment}_{timestamp}.log"

    logger = logging.getLogger(f"{algorithm}.{experiment}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Prevent duplicate messages if called more than once.
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Display messages in the terminal.
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    # Save messages to the log file.
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info("Started %s %s", algorithm, experiment)
    logger.info("Log file: %s", log_file)

    # Automatically log unexpected errors and their tracebacks.
    def log_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        logger.error(
            "Experiment failed with an unexpected error",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

    sys.excepthook = log_exception

    return logger