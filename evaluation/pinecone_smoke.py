"""Explicit live check using three synthetic records and one temporary namespace."""
import logging
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import psutil

from evaluation.common import evaluation_owner


def run():
    logging.disable(logging.CRITICAL)
    from app.config import settings
    from app.rag import vector_store as store
    from app.rag.hybrid_retriever import retrieve_hybrid
    from app.storage.database import initialize_database

    workspace = str(uuid4())
    texts = ["Orchid observatory uses solar panels for renewable energy.",
             "The library lends books about marine habitats.", "Bakers measure flour for bread."]
    docs = [dict(document_id="sample", text=text, filename="synthetic.pdf", page=n,
                 modality="text", parent_id=str(n), parent_text="Context: " + text)
            for n, text in enumerate(texts, 1)]
    with evaluation_owner(), TemporaryDirectory(dir=".") as tmp, patch.multiple(
        settings, DATABASE_PATH=Path(tmp)/"smoke.db", REDIS_ENABLED=False
    ), patch.object(store, "active_documents", return_value=["sample"]):
        initialize_database()
        index = store.initialize_collection()
        name, _ = store.scope(workspace)
        print("Connected. Schema verified.")
        try:
            ids = store.add_documents(docs, workspace)
            print("Visible records", len(ids))
            rows = retrieve_hybrid("What powers the Orchid observatory?", workspace, top_k=3)
            print("Results", [(r["page"], r.get("dense_rank"), r.get("sparse_rank"), r["rrf_rank"],
                                r.get("rerank_rank"), r.get("rerank_score")) for r in rows])
            assert rows[0]["page"] == 1 and rows[0]["context_expanded"]
            assert all(rows[0].get(k) for k in ("dense_rank", "sparse_rank", "rerank_rank"))
        finally:
            from time import sleep
            index.delete(namespace=name, delete_all=True)
            for wait in (1, 2, 4):
                sleep(wait)
                if not index.fetch(namespace=name, filter={"document_id": {"$eq": "sample"}}, limit=1).documents:
                    print("Synthetic records removed")
                    break
            else:
                raise RuntimeError("Cleanup unconfirmed")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        import traceback
        for frame in traceback.extract_tb(exc.__traceback__):
            if "site-packages" not in frame.filename:
                print(Path(frame.filename).name, frame.lineno)
        print(type(exc).__name__, getattr(exc, "status_code", None))
        raise SystemExit(1) from None
    finally:
        memory = psutil.Process().memory_info()
        if hasattr(memory, "peak_wset"):
            print("Peak working set MiB", round(memory.peak_wset / 2**20, 2))
        else:
            print("Final RSS MiB", round(memory.rss / 2**20, 2))
