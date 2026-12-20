"""Benchmark isolation, timing and artifact helpers."""

import json
import os
from contextlib import contextmanager
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4


ROOT = Path(__file__).resolve().parent


def save(name, result):
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def timed(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


def summary(samples):
    ordered = sorted(samples)
    return {
        "n": len(samples), "mean_ms": mean(samples), "median_ms": median(samples),
        "p95_ms": ordered[ceil(0.95 * len(samples)) - 1]
    }


@contextmanager
def evaluation_owner():
    """Give command-line tools their own local scope outside the public API."""
    from app.storage.database import owner

    token = owner.set("evaluation-" + uuid4().hex)
    try:
        yield
    finally:
        owner.reset(token)


@contextmanager
def isolated():
    """Run in a fresh process so cached clients never point at user data."""
    with TemporaryDirectory() as directory, patch.dict(os.environ, {
        "LANGCHAIN_TRACING_V2": "false", "LANGSMITH_TRACING": "false",
    }):
        from app.config import settings
        from app.storage.database import initialize_database
        from app.rag.vector_store import get_pinecone, initialize_collection

        if get_pinecone.cache_info().currsize:
            raise RuntimeError("Run benchmarks in a fresh Python process.")
        root = Path(directory)
        paths = {name: root / name for name in (
            "DOCUMENTS_DIR", "IMAGES_DIR", "TABLES_DIR", "REPORTS_DIR"
        )}
        paths.update(REDIS_ENABLED=False, DATABASE_PATH=root / "runs.db", CHECKPOINT_DB_PATH=root / "checkpoints.db")
        with patch.multiple(settings, **paths), evaluation_owner():
            settings.create_directories()
            initialize_database()
            try:
                yield root
            finally:
                if get_pinecone.cache_info().currsize:
                    get_pinecone().close()
                get_pinecone.cache_clear()
                initialize_collection.cache_clear()
