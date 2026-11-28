
"""
Automotive AI Intelligence Agent (AAIA)
Module: logger

Description:
    Provides centralized application logging with console
    output, rotating log files, and configurable severity
    levels.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from aaia.utils.config_loader import LoggingConfig

# ==================================================
# Constants
# ==================================================

LOGGER_NAME = "aaia"

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Maximum log file size: 5 MiB
MAX_LOG_FILE_SIZE = 5 * 1024 * 1024

# Maximum number of archived log files
BACKUP_COUNT = 3

LOG_FORMAT = (
    "%(asctime)s | "
    "%(levelname)-8s | "
    "%(name)s | "
    "%(message)s"
)

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


# ==================================================
# Custom Exceptions
# ==================================================


class LoggingConfigurationError(Exception):
    """Raised when application logging cannot be configured."""


# ==================================================
# Logging Configuration
# ==================================================


def setup_logging(config: LoggingConfig) -> logging.Logger:
    """Configure and return the application logger."""

    log_level = getattr(logging, config.level, None)

    if not isinstance(log_level, int):
        raise LoggingConfigurationError(
            f"Invalid logging level: {config.level}"
        )

    # Resolve the log directory independently of the
    # terminal's current working directory.
    log_directory = Path(config.directory).expanduser()

    if not log_directory.is_absolute():
        log_directory = PROJECT_ROOT / log_directory

    log_filename = Path(config.filename)

    # Prevent the filename from containing directory paths.
    if (
        log_filename.name != config.filename
        or config.filename in ("", ".", "..")
    ):
        raise LoggingConfigurationError(
            "Log filename must be a valid filename."
        )

    log_file = log_directory / log_filename

    # Create the logging directory if it does not exist.
    try:
        log_directory.mkdir(parents=True, exist_ok=True)

    except OSError as error:
        raise LoggingConfigurationError(
            f"Unable to create log directory: {log_directory}"
        ) from error

    formatter = logging.Formatter(
        fmt=LOG_FORMAT,
        datefmt=DATE_FORMAT,
    )

    # Create the rotating file handler.
    try:
        file_handler = RotatingFileHandler(
            filename=log_file,
            maxBytes=MAX_LOG_FILE_SIZE,
            backupCount=BACKUP_COUNT,
            encoding="utf-8",
        )

    except OSError as error:
        raise LoggingConfigurationError(
            f"Unable to open log file: {log_file}"
        ) from error

    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    # Create the console handler.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    # Configure the application-level logger.
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(log_level)

    # Prevent messages from propagating to the root logger.
    logger.propagate = False

    # Remove existing handlers to prevent duplicate logs
    # when logging is configured more than once.
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.debug(
        "Logging initialized successfully. File: %s",
        log_file,
    )

    return logger


# ==================================================
# Module Logger Interface
# ==================================================


def get_logger(module_name: str) -> logging.Logger:
    """Return a logger associated with an application module."""

    if module_name == LOGGER_NAME:
        return logging.getLogger(LOGGER_NAME)

    if module_name.startswith(f"{LOGGER_NAME}."):
        return logging.getLogger(module_name)

    return logging.getLogger(
        f"{LOGGER_NAME}.{module_name}"
    )


# ==================================================
# Logging Shutdown
# ==================================================


def shutdown_logging() -> None:
    """Release resources owned by the application logger."""

    logger = logging.getLogger(LOGGER_NAME)

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

        try:
            handler.flush()
        finally:
            handler.close()

