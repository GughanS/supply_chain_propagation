"""
src/utils/logger.py
───────────────────
Centralized, structured logging using loguru.

Features:
  - Colored stderr output with configurable level
  - Rotating file sink (10 MB per file, 7-day retention)
  - Module-specific child loggers
  - Serialised JSON log option for production environments

Usage:
    from src.utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Supply chain graph built", nodes=40, edges=112)
"""

import sys
from pathlib import Path
from loguru import logger as _base_logger


# ─── Default configuration ────────────────────────────────────────────────────
_LOG_DIR = Path("logs")
_LOG_DIR.mkdir(parents=True, exist_ok=True)

_LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{line}</cyan> — "
    "<level>{message}</level>"
)

_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{line} — {message}"
)

_configured = False


def _configure(level: str = "DEBUG", json: bool = False) -> None:
    """
    One-time logger configuration. Safe to call multiple times;
    subsequent calls are no-ops.
    """
    global _configured
    if _configured:
        return

    _base_logger.remove()  # drop default handler

    # ── stderr (human-readable, colored) ──────────────────────────────────────
    _base_logger.add(
        sys.stderr,
        level=level,
        format=_LOG_FORMAT,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )

    # ── rotating file sink ────────────────────────────────────────────────────
    _base_logger.add(
        _LOG_DIR / "supply_chain_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        format=_FILE_FORMAT,
        rotation="10 MB",
        retention="7 days",
        compression="gz",
        backtrace=True,
        diagnose=False,
        serialize=json,
    )

    _configured = True


def get_logger(name: str, level: str = "DEBUG"):
    """
    Return a module-specific logger bound with `name`.

    Parameters
    ----------
    name : str
        Module name, typically ``__name__``.
    level : str
        Minimum log level for this logger.

    Returns
    -------
    loguru.Logger
        Logger instance.
    """
    _configure(level=level)
    return _base_logger.bind(name=name)
