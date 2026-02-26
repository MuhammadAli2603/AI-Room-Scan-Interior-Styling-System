"""
Centralized logging setup for the AI Room Scan & Interior Styling System.

Creates a logger with two handlers:
  - Console: INFO level, human-readable format.
  - File: DEBUG level, timestamped filename in the session output directory.

Usage:
    from src.utils.logger import setup_logger

    logger = setup_logger("pipeline", output_dir="./outputs", level="INFO")
    logger.info("Starting pipeline")
    logger.debug("Frame shape: %s", frame.shape)

References:
    SDD Section 8.3 (logging strategy)
    BestPractices: use logger.* never print()
"""

import logging
import os
from datetime import datetime


def setup_logger(
    name: str,
    output_dir: str = "./outputs",
    level: str = "INFO",
) -> logging.Logger:
    """
    Create and configure a named logger with console and file handlers.

    The console handler emits INFO+ messages.
    The file handler emits DEBUG+ messages with full detail.

    Args:
        name: Logger name (e.g. 'pipeline', 'step1').
        output_dir: Directory where the log file is written.
                    Created automatically if it does not exist.
        level: Root log level string ('DEBUG', 'INFO', 'WARNING', 'ERROR').

    Returns:
        Configured logging.Logger instance.

    Example:
        logger = setup_logger("pipeline", output_dir="./outputs/session_x")
        logger.info("Processing frame %d/%d", i, total)
    """
    os.makedirs(output_dir, exist_ok=True)

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if setup_logger is called more than once
    if logger.handlers:
        return logger

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(logging.DEBUG)  # Root level: capture everything

    # ── Console handler ───────────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_format = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_format)

    # ── File handler ──────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"pipeline_{timestamp}.log"
    log_path = os.path.join(output_dir, log_filename)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        fmt="%(asctime)s [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.debug("Logger '%s' initialised. Log file: %s", name, log_path)
    return logger


def log_step_start(logger: logging.Logger, step_name: str) -> None:
    """
    Log a clearly visible header when a pipeline step begins.

    Args:
        logger: The active logger instance.
        step_name: Human-readable step name (e.g. 'Input Processing').
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info("  STARTING: %s", step_name)
    logger.info(separator)


def log_step_end(
    logger: logging.Logger,
    step_name: str,
    duration: float,
) -> None:
    """
    Log a step completion message with elapsed time.

    Args:
        logger: The active logger instance.
        step_name: Human-readable step name.
        duration: Elapsed time in seconds.
    """
    logger.info("  COMPLETED: %s in %.2fs", step_name, duration)
    logger.info("-" * 60)
