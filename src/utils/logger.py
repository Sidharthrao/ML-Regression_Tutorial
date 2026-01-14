"""
Logging utility module.
Provides centralized logging configuration for the entire pipeline.
"""
import logging
import sys
from pathlib import Path
from typing import Optional

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.config import LOG_CONFIG


def setup_logger(
    name: str,
    log_file: Optional[Path] = None,
    log_level: str = "INFO",
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Set up and configure a logger.
    
    Args:
        name: Logger name (typically module name)
        log_file: Path to log file (defaults to config LOG_CONFIG)
        log_level: Logging level (defaults to config LOG_CONFIG)
        format_string: Log format string (defaults to config LOG_CONFIG)
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Prevent duplicate handlers
    if logger.handlers:
        return logger
    
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    
    # Use configuration defaults if not provided
    if log_file is None:
        log_file = Path(LOG_CONFIG["log_file"])
    if format_string is None:
        format_string = LOG_CONFIG["format"]
    
    # Create formatter
    formatter = logging.Formatter(format_string)
    
    # File handler
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger



