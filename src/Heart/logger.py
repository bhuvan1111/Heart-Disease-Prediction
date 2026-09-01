import logging
import os
from datetime import datetime
from pathlib import Path

# Create unique log file name with timestamp
LOG_FILE = f"{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"

logger = logging.getLogger("HeartDiseasePrediction")
logger.setLevel(logging.INFO)

# Console / Stream handler (always supported on serverless / cloud)
if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

# Optional file logging (handles read-only serverless filesystems gracefully)
try:
    if os.environ.get("VERCEL") or os.environ.get("AWS_EXECUTION_ENV"):
        LOGS_DIR = Path("/tmp/logs")
    else:
        LOGS_DIR = Path("logs")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_FILE_PATH = LOGS_DIR / LOG_FILE

    file_handler = logging.FileHandler(LOG_FILE_PATH)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(lineno)d %(name)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(file_handler)
except (PermissionError, OSError):
    pass  # Fallback to console logging on read-only filesystems

