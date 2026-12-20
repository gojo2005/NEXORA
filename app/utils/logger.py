
"""
This file provides centralized logging utilities for NEXORA.
It standardizes application logs so that research operations,
warnings and errors can be monitored and debugged easily.
"""

import logging

from app.config import settings


def configure_logging() -> None:
    """Configure application-wide logging."""

    for library in ("httpx", "httpcore", "groq", "arxiv", "pinecone"):
        logging.getLogger(library).setLevel(logging.WARNING)
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
        datefmt="%Y-%m-%d %H:%M:%S"
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for an application module."""

    configure_logging()

    return logging.getLogger(name)
