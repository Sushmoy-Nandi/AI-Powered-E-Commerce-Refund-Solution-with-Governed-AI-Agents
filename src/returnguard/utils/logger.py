import logging
import sys
import tempfile
from pathlib import Path

LOG_DIR = Path("logs")
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE_PATH = LOG_DIR / "returnguard.log"
except OSError:
    LOG_DIR = Path(tempfile.gettempdir()) / "returnguard_logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE_PATH = LOG_DIR / "returnguard.log"

LOGGING_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s"


def get_logger(name: str = "returnguard") -> logging.Logger:
    """Create or retrieve a configured structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(LOGGING_FORMAT)

        file_handler = logging.FileHandler(LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        logger.propagate = False
    return logger


logger = get_logger("returnguard")
