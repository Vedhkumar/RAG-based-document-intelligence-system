"""
Structured logging setup using *structlog*.

Every module should do:
    from src.logger import get_logger
    logger = get_logger(__name__)
"""

from __future__ import annotations

import logging
import sys

import structlog

from src.config import settings


def setup_logging() -> None:
    """Configure structlog + stdlib logging once at application startup."""

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level),
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a namespaced structured logger."""
    return structlog.get_logger(name)
