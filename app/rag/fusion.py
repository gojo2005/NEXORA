"""
This file implements Reciprocal Rank Fusion for NEXORA.
It combines ranked results from dense and sparse retrieval
without directly comparing their incompatible relevance scores.
"""

from app.config import settings
from app.utils.logger import get_logger


logger = get_logger(__name__)


def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int | None = None
) -> list[dict]:
    """Combine dense and sparse rankings using RRF."""

    fusion_constant = (
        settings.RRF_K
        if k is None
        else k
    )

    if fusion_constant < 1:
        raise ValueError(
            "RRF constant must be positive."
        )

    fused_documents: dict[str, dict] = {}

    ranked_lists = [
        ("dense", dense_results),
        ("sparse", sparse_results)
    ]

    for retrieval_type, results in ranked_lists:

        # Prevent duplicate contributions within one ranking
        seen_ids = set()

        for rank, document in enumerate(
            results,
            start=1
        ):

            chunk_id = document["chunk_id"]

            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)

            # Initialize a new fused document
            if chunk_id not in fused_documents:

                fused_documents[chunk_id] = {
                    **document,
                    "rrf_score": 0.0,
                    "retrieval_sources": []
                }

            fused = fused_documents[chunk_id]

            # Preserve scores from both retrieval systems
            score_key = f"{retrieval_type}_score"

            if score_key in document:
                fused[score_key] = document[score_key]

            fused[f"{retrieval_type}_rank"] = rank

            # Add the reciprocal rank contribution
            fused["rrf_score"] += (
                1.0 / (fusion_constant + rank)
            )

            fused["retrieval_sources"].append(
                retrieval_type
            )

    # Sort by descending combined RRF score
    results = sorted(
        fused_documents.values(),
        key=lambda document: document["rrf_score"],
        reverse=True
    )

    # Attach final fused rank
    for rank, document in enumerate(
        results,
        start=1
    ):
        document["rrf_rank"] = rank

    logger.info(
        "RRF produced %s unique candidates",
        len(results)
    )

    return results