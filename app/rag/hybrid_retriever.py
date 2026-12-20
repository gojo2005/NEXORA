"""
This file combines all retrieval strategies used by NEXORA.
It orchestrates dense retrieval, BM25, rank fusion, reranking
and parent-child expansion into a unified retrieval pipeline.
"""

import asyncio

from time import perf_counter

from app.config import settings

from app.rag.dense_retriever import retrieve_dense
from app.rag.sparse_retriever import retrieve_sparse
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.references import (caption_match, extract_requested_pages, figure_labels,
                                prioritize_references, table_labels)
from app.rag.table_lookup import recover_tables
from app.rag.reranker import rerank_documents
from app.rag.parent_retriever import expand_parent_context

from app.utils.logger import get_logger


logger = get_logger(__name__)


def retrieve_hybrid(
    query: str,
    workspace_id: str,
    top_k: int | None = None,
    use_reranking: bool = True,
    expand_parents: bool = True
) -> list[dict]:
    """Execute the complete hybrid retrieval pipeline."""

    start_time = perf_counter()

    query = query.strip()

    if not query:
        raise ValueError(
            "Retrieval query cannot be empty."
        )

    if not workspace_id or not workspace_id.strip():
        raise ValueError(
            "Workspace ID is required."
        )

    limit = (
        settings.RERANK_TOP_K
        if top_k is None
        else top_k
    )

    if limit < 1:
        raise ValueError(
            "top_k must be positive."
        )

    logger.info(
        "Starting hybrid retrieval"
    )

    # ======================================
    # Step 1: Dense semantic retrieval
    # ======================================

    pages = extract_requested_pages(query)
    figures = figure_labels(query)
    tables = table_labels(query)
    search_error = None

    def search(retriever, count):
        nonlocal search_error
        try:
            return retriever(query=query, workspace_id=workspace_id, top_k=count)
        except Exception as exc:
            if not tables:
                raise
            search_error = exc
            return []

    dense_results = search(retrieve_dense, settings.DENSE_TOP_K)

    # ======================================
    # Step 2: Sparse keyword retrieval
    # ======================================

    sparse_results = search(retrieve_sparse, settings.SPARSE_TOP_K)

    # ======================================
    # Step 3: Reciprocal Rank Fusion
    # ======================================

    fused_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        sparse_results=sparse_results
    )

    caption = not tables and not figures and any(caption_match(query, r) for r in fused_results)
    if tables or caption:
        fused_results = recover_tables(query, workspace_id, pages, tables, fused_results)
    if not fused_results:
        if search_error:
            raise search_error
        return []

    # ======================================
    # Step 4: Cross-encoder reranking
    # ======================================

    if use_reranking:

        ranked_results = rerank_documents(
            query=query,
            documents=fused_results,
            top_k=len(fused_results) if pages or figures or tables or caption else limit
        )

    else:

        ranked_results = fused_results

    if pages or figures or tables:
        ranked_results = prioritize_references(ranked_results, pages, figures, tables)
    if caption:
        ranked_results.sort(key=lambda r: not (caption_match(query, r)
                                                and (not pages or r["page"] in pages)))
    if search_error:
        for row in ranked_results:
            row["rerank_warning"] = "One or more hosted retrieval paths were unavailable."
    ranked_results = ranked_results[:limit]

    # ======================================
    # Step 5: Parent-child context expansion
    # ======================================

    if expand_parents:

        final_results = expand_parent_context(
            ranked_results
        )

    else:

        final_results = ranked_results

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Hybrid retrieval completed in %.3f seconds "
        "with %s final contexts",
        elapsed_time,
        len(final_results)
    )

    return final_results


async def aretrieve_hybrid(
    query: str,
    workspace_id: str,
    top_k: int | None = None,
    use_reranking: bool = True,
    expand_parents: bool = True
) -> list[dict]:
    """Run hybrid retrieval without blocking the event loop."""

    return await asyncio.to_thread(
        retrieve_hybrid,
        query=query,
        workspace_id=workspace_id,
        top_k=top_k,
        use_reranking=use_reranking,
        expand_parents=expand_parents
    )
