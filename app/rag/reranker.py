"""Bounded hosted reranking. Surface any fallback to fused ranks."""
import math
from app.rag.pinecone_client import get_pinecone

from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _scores(query: str, texts: list[str], limit: int) -> dict[int, float]:
    result = get_pinecone().inference.rerank(
        model="bge-reranker-v2-m3", query=query, documents=texts,
        top_n=limit, return_documents=False, parameters={"truncate": "END"},
    )
    return {int(item.index): float(item.score) for item in result.data}


def rerank_documents(query: str, documents: list[dict], top_k: int | None = None) -> list[dict]:
    if not documents:
        return []
    limit = min(len(documents), settings.RERANK_TOP_K if top_k is None else top_k)
    if not query.strip() or limit < 1:
        raise ValueError("Provide a query and positive result count.")
    reason = "Hosted reranking disabled or unconfigured."
    if settings.rerank_configured:
        try:
            scores = _scores(query[:1500], [d["text"][:1800] for d in documents], limit)
            if len(scores) < limit or any(i < 0 or i >= len(documents) or not math.isfinite(s)
                                          for i, s in scores.items()):
                raise ValueError("Invalid reranking response.")
            order = sorted(scores, key=scores.get, reverse=True)[:limit]
            return [{**documents[i], "rerank_score": scores[i], "rerank_rank": rank}
                    for rank, i in enumerate(order, 1)]
        except Exception as exc:
            reason = ("Reranking rate limit reached." if getattr(exc, "status_code", 0) == 429
                      else "Hosted reranking unavailable.")
    warning = reason + " Using reciprocal rank fusion."
    logger.warning(warning)
    return [{**item, "rerank_warning": warning} for item in documents[:limit]]
