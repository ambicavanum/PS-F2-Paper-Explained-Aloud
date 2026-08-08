"""Shared utilities for logging and filesystem setup."""

from __future__ import annotations

import logging
from pathlib import Path


def get_logger(name: str) -> logging.Logger:
    """Return a named application logger."""
    return logging.getLogger(name)


def configure_logging(log_level: str, logs_dir: Path) -> None:
    """Configure application logging.

    TODO: Add structured logging and file rotation for production deployment.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def ensure_directories(paths: list[Path]) -> None:
    """Create required directories when the application starts.

    TODO: Integrate this startup helper into the composition root.
    """
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
