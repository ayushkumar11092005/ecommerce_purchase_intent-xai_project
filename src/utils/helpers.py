import logging
from pathlib import Path

def setup_logger(name: str):
    """Setup a standardized logger for modules."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    return logging.getLogger(name)

def ensure_directory(path_str: str):
    """Ensure a directory exists, create if it doesn't."""
    p = Path(path_str)
    p.mkdir(parents=True, exist_ok=True)
    return p