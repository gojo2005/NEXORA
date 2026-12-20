"""
This file implements the Document Research Agent of NEXORA.
It retrieves relevant evidence from uploaded documents using
Hybrid RAG and preserves document metadata for citations.
"""

from time import perf_counter

from app.agents.models import (
    MAX_EVIDENCE_CONTENT,
    ResearchTask,
    ResearchEvidence,
    AgentResult
)

from app.rag.hybrid_retriever import retrieve_hybrid

from app.utils.logger import get_logger


logger = get_logger(__name__)

MAX_DOCUMENT_EVIDENCE = 8

MAX_CONTENT_LENGTH = 8000


def run_document_agent(
    task: ResearchTask,
    workspace_id: str
) -> AgentResult:
    """Execute a delegated document research task."""

    start_time = perf_counter()

    evidence = []
    errors = []
    warnings = []
    seen_chunks = set()

    logger.info(
        "Document Research Agent started: %s",
        task.task_id
    )

    try:

        if not workspace_id:
            raise ValueError(
                "Workspace ID is required."
            )

        # ==========================================
        # Step 1: Execute Hybrid RAG
        # ==========================================

        results = retrieve_hybrid(
            query=task.query,
            workspace_id=workspace_id,
            top_k=MAX_DOCUMENT_EVIDENCE,
            use_reranking=True,
            expand_parents=True
        )

        # ==========================================
        # Step 2: Process retrieved chunks
        # ==========================================

        for result in results:

            if not isinstance(result, dict):
                continue

            if result.get("rerank_warning") and result["rerank_warning"] not in warnings:
                warnings.append(result["rerank_warning"])
            metadata = {
                **(result.get("metadata") or {}),
                **(result.get("payload") or {}),
                **result
            }

            content = (
                metadata.get("parent_text")
                or metadata.get("parent_content")
                or metadata.get("expanded_text")
                or metadata.get("text")
                or metadata.get("content")
                or ""
            )

            if not isinstance(content, str):
                continue

            if not content.strip():
                continue

            document_id = metadata.get("document_id")

            filename = (
                metadata.get("filename")
                or metadata.get("document_name")
                or "Uploaded document"
            )

            page = metadata.get("page")

            if page is None:
                page = metadata.get("page_number")

            chunk_id = metadata.get("chunk_id")

            # ==========================================
            # Step 3: Remove duplicate evidence
            # ==========================================

            chunk_key = (
                document_id,
                page,
                chunk_id or content
            )

            if chunk_key in seen_chunks:
                continue

            seen_chunks.add(chunk_key)

            # ==========================================
            # Step 4: Identify content modality
            # ==========================================

            modality = str(
                metadata.get("modality")
                or metadata.get("content_type")
                or metadata.get("element_type")
                or "text"
            ).lower()

            source_type = (
                modality
                if modality in (
                    "table", "ocr", "image", "chart"
                )
                else "document"
            )

            # ==========================================
            # Step 5: Preserve retrieval scores
            # ==========================================

            relevance_score = metadata.get(
                "rerank_score"
            )

            if relevance_score is None:
                relevance_score = metadata.get(
                    "rrf_score"
                )

            # ==========================================
            # Step 6: Create research evidence
            # ==========================================

            # For oversized parents retain the matched rows with their repeated
            # header instead of silently dropping a late match at the context cap.
            excerpt = source_type == "table" and len(content) > MAX_EVIDENCE_CONTENT
            if excerpt:
                content = metadata.get("child_text") or content

            evidence.append(

                ResearchEvidence(
                    source_type=source_type,
                    title=filename,
                    content=content[
                        :MAX_CONTENT_LENGTH
                    ],
                    document_id=document_id,
                    filename=filename,
                    page=page,
                    relevance_score=relevance_score,
                    metadata={
                        "task_id": task.task_id,
                        "workspace_id": workspace_id,
                        "chunk_id": chunk_id,
                        "modality": modality,
                        "table_label": metadata.get("table_label"),
                        "table_excerpt": excerpt,
                        "caption": metadata.get("caption"),
                        "native_fallback": metadata.get("native_fallback", False),
                        "dense_score": metadata.get(
                            "dense_score"
                        ),
                        "sparse_score": metadata.get(
                            "sparse_score"
                        ),
                        "rrf_score": metadata.get(
                            "rrf_score"
                        ),
                        "rerank_score": metadata.get(
                            "rerank_score"
                        )
                    }
                )
            )

            if len(evidence) >= MAX_DOCUMENT_EVIDENCE:
                break

    except Exception as error:

        logger.warning(
            "Document research failed: %s",
            type(error).__name__
        )

        errors.append(
            "Pinecone retrieval unavailable. Check configuration and inference quota."
        )

    # ==========================================
    # Step 7: Determine execution status
    # ==========================================

    if not evidence:

        status = "failed"

        if not errors:
            errors.append(
                "No relevant document evidence found."
            )

    elif errors:

        status = "partial"

    else:

        status = "completed"

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Document Agent collected %s sources "
        "in %.3f seconds",
        len(evidence),
        elapsed_time
    )

    return AgentResult(
        task_id=task.task_id,
        agent="document",
        query=task.query,
        status=status,
        evidence=evidence,
        summary=(
            f"Retrieved {len(evidence)} "
            "document evidence chunks."
        ),
        errors=errors,
        warnings=warnings,
        execution_time_seconds=round(
            elapsed_time, 3
        )
    )
