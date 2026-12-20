"""Pinecone hosted dense inference and native BM25 in one document index."""
from hashlib import sha256
import json
from time import sleep
from math import isfinite
from uuid import uuid4

from app.config import settings
from app.rag.pinecone_client import get_pinecone, initialize_collection
from app.storage import redis_cache, sessions
from app.storage.database import database_session, namespace


def scope(workspace_id: str) -> tuple[str, dict]:
    if not workspace_id.strip():
        raise ValueError("Workspace ID is required.")
    tenant = sha256(namespace().encode()).hexdigest()
    name = sha256(f"{tenant}:{workspace_id}".encode()).hexdigest()
    return name, {"tenant": tenant, "workspace_id": workspace_id}


def active_documents(workspace_id: str) -> list[str]:
    with database_session() as db:
        return [row[0] for row in db.execute(
            "SELECT id FROM documents WHERE workspace_id=? AND status IN ('partial','completed') ORDER BY id",
            (workspace_id,),
        )]


def embed(texts: list[str], kind: str) -> list[list[float]]:
    result = get_pinecone().inference.embed(
        model=settings.EMBEDDING_MODEL, inputs=texts,
        parameters={"input_type": kind, "truncate": "END", "dimension": 1024},
    )
    vectors = [item.values for item in result.data]
    if len(vectors) != len(texts) or any(len(v) != 1024 for v in vectors):
        raise RuntimeError("Incomplete Pinecone embedding response.")
    return vectors


def query_vector(query: str) -> list[float]:
    key = redis_cache.key("embedding", settings.EMBEDDING_MODEL + ":" + query)
    raw = None if redis_cache.refresh.get() else redis_cache.execute("get", key)
    if raw:
        try:
            vector = json.loads(raw)
            if isinstance(vector, list) and len(vector) == 1024 and all(isinstance(v, (float, int)) and isfinite(v) for v in vector):
                return vector
        except (TypeError, ValueError):
            pass
    vector = embed([query], "query")[0]
    redis_cache.execute("set", key, json.dumps(vector), ex=3600)
    return vector


def add_documents(documents: list[dict], workspace_id: str) -> list[str]:
    if not documents:
        return []
    name, tags = scope(workspace_id)
    index = initialize_collection()
    sessions.track_namespace(name)
    ids = []
    for start in range(0, len(documents), 32):
        batch = documents[start:start + 32]
        vectors = embed([item["text"] for item in batch], "passage")
        records = []
        for item, vector in zip(batch, vectors, strict=True):
            uid = str(uuid4())
            payload = {**item, "workspace_id": workspace_id, "chunk_id": uid}
            payload.pop("asset_path", None)
            records.append({"_id": uid, **tags, "document_id": item["document_id"],
                            "body": item["text"], "embedding": vector,
                            "payload": json.dumps(payload, ensure_ascii=False)})
            ids.append(uid)
        index.upsert(namespace=name, documents=records)
    # Acknowledged writes may take time to become visible. Poll missing IDs only.
    pending = set(ids)
    for delay in (0.3, 0.7, 1.5, 3, 5):
        sleep(delay)
        missing = list(pending)
        for start in range(0, len(missing), 100):
            found = index.fetch(namespace=name, ids=missing[start:start + 100], include_fields=["document_id"])
            pending.difference_update(found.documents)
        if not pending:
            return ids
    raise TimeoutError("Pinecone indexing visibility was not confirmed.")


def search_vectors(query: str, workspace_id: str, top_k: int | None = None, using: str = "dense") -> list[dict]:
    limit = settings.DENSE_TOP_K if top_k is None else top_k
    if limit < 1 or not query.strip():
        raise ValueError("Provide a query and positive result count.")
    name, tags = scope(workspace_id)
    ids = active_documents(workspace_id)
    if not ids:
        return []
    key = redis_cache.key("retrieval", json.dumps([settings.PINECONE_INDEX, name, using, query, ids, limit]))
    raw = None if redis_cache.refresh.get() else redis_cache.execute("get", key)
    if raw:
        try:
            rows = json.loads(raw)
            if isinstance(rows, list) and all(r["document_id"] in ids and r["workspace_id"] == workspace_id for r in rows):
                return rows
        except (TypeError, ValueError, KeyError):
            pass
    index = initialize_collection()
    dense = using == "dense"
    clause = ({"type": "dense_vector", "field": "embedding", "values": query_vector(query)}
              if dense else {"type": "text", "fields": ["body"], "query": query})
    filters = {k: {"$eq": v} for k, v in tags.items()}
    filters["document_id"] = {"$in": ids}
    hits = index.search(namespace=name, score_by=[clause], top_k=limit, filter=filters,
                        include_fields=["payload", "tenant", "workspace_id", "document_id"])
    rows = []
    for hit in hits.matches:
        if any(hit.get(k) != v for k, v in tags.items()) or hit.get("document_id") not in ids:
            continue
        row = json.loads(hit.get("payload"))
        if row.get("workspace_id") == workspace_id and row.get("document_id") == hit.get("document_id"):
            rows.append({**row, "chunk_id": hit.id, "dense_score" if dense else "sparse_score": float(hit.score)})
    if rows and settings.REDIS_ENABLED:
        redis_cache.execute("set", key, json.dumps(rows), ex=600)
    return rows


def delete_document(workspace_id: str, document_id: str) -> None:
    name, tags = scope(workspace_id)
    filters = {k: {"$eq": v} for k, v in {**tags, "document_id": document_id}.items()}
    initialize_collection().delete(namespace=name, filter=filters)


def delete_workspace_vectors(workspace_id: str) -> None:
    name, _ = scope(workspace_id)
    initialize_collection().delete(namespace=name, delete_all=True)
