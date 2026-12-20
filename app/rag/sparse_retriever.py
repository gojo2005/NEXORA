"""Query Pinecone's native BM25 index."""
from app.config import settings
from app.rag.vector_store import search_vectors


def retrieve_sparse(query: str, workspace_id: str, top_k: int | None = None) -> list[dict]:
    rows = search_vectors(query, workspace_id, settings.SPARSE_TOP_K if top_k is None else top_k, using="bm25")
    for rank, row in enumerate(rows, 1):
        row["sparse_rank"] = rank
    return rows
