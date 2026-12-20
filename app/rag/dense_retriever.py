
"""
This file implements dense semantic retrieval for NEXORA.
It searches Pinecone using hosted query embeddings and returns
ranked document chunks based on semantic similarity.
"""

from app.config import settings
from app.rag.vector_store import search_vectors
from app.utils.logger import get_logger


logger = get_logger(__name__)


def retrieve_dense(
    query: str,
    workspace_id: str,
    top_k: int | None = None
) -> list[dict]:
    """Retrieve relevant chunks using dense vector search."""

    limit = (
        settings.DENSE_TOP_K
        if top_k is None
        else top_k
    )

    results = search_vectors(
        query=query,
        workspace_id=workspace_id,
        top_k=limit
    )

    # Attach rank information for Reciprocal Rank Fusion
    for rank, document in enumerate(
        results,
        start=1
    ):

        document["dense_rank"] = rank

    logger.info(
        "Dense retrieval returned %s chunks",
        len(results)
    )

    return results
