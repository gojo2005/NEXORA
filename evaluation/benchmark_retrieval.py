"""Compare the installed NEXORA retrieval stages on a fixed labeled corpus."""

import json
import logging
from statistics import mean
from unittest.mock import patch

from evaluation.common import ROOT, isolated, save, summary, timed
from evaluation.retrieval_metrics import score

K = 3
WORKSPACE = "evaluation"


def corpus(documents):
    passages = []
    for name, texts in documents.items():
        for index, text in enumerate(texts):
            start = index // 2 * 2
            passages.append({
                "passage": f"{name}{index + 1}", "document_id": name,
                "filename": name + ".txt", "page": start // 2 + 1, "text": text,
                "parent_id": f"{name}-{start}", "parent_text": " ".join(texts[start:start + 2])
            })
    return passages


def run():
    from app.config import settings
    from app.rag import vector_store
    from app.rag.dense_retriever import retrieve_dense
    from app.rag.sparse_retriever import retrieve_sparse
    from app.rag.fusion import reciprocal_rank_fusion
    from app.rag.reranker import rerank_documents
    from app.rag.parent_retriever import expand_parent_context

    dataset = json.loads((ROOT / "golden_dataset.json").read_text(encoding="utf-8"))
    passages = corpus(dataset["documents"])
    texts = {p["passage"]: p["text"] for p in passages}
    _, index_ms = timed(vector_store.add_documents, passages, WORKSPACE)

    def measure(question):
        dense, dense_ms = timed(retrieve_dense, question, WORKSPACE, settings.DENSE_TOP_K)
        sparse, sparse_ms = timed(retrieve_sparse, question, WORKSPACE, settings.SPARSE_TOP_K)
        fused, fusion_ms = timed(reciprocal_rank_fusion, dense, sparse)
        ranked, rerank_ms = timed(rerank_documents, question, fused, K)
        if not ranked or any("rerank_warning" in item for item in ranked):
            raise RuntimeError("Hosted reranking unavailable. No benchmark saved.")
        parents, expand_ms = timed(expand_parent_context, ranked)
        hybrid_ms = dense_ms + sparse_ms + fusion_ms
        return {
            "dense": (dense[:K], dense_ms), "bm25": (sparse[:K], sparse_ms),
            "rrf": (fused[:K], hybrid_ms),
            "reranked": (ranked, hybrid_ms + rerank_ms),
            "expanded": (parents, hybrid_ms + rerank_ms + expand_ms)
        }, rerank_ms, len(fused)

    first, first_rerank, _ = measure(dataset["queries"][0]["question"])
    rows = []
    for case in dataset["queries"]:
        relevant = set(case["relevant"])
        assert relevant <= texts.keys()
        runs, rerank_ms, candidates = measure(case["question"])
        row = {**case, "rerank_ms": rerank_ms, "candidates": candidates, "runs": {}}
        for name, (items, elapsed) in runs.items():
            ranking = [item["passage"] for item in items]
            covered = [pid for pid in sorted(relevant) if any(texts[pid] in i["text"] for i in items)]
            row["runs"][name] = {
                **score(ranking, relevant, K), "ids": ranking, "ms": elapsed,
                "context_recall": len(covered) / len(relevant),
                "characters": sum(len(i["text"]) for i in items)
            }
        rows.append(row)

    aggregate = {}
    for name in first:
        samples = [row["runs"][name] for row in rows]
        aggregate[name] = {
            **{key: mean(item[key] for item in samples)
               for key in ("precision", "recall", "rr", "ndcg", "context_recall", "characters")},
            **summary([item["ms"] for item in samples])
        }
    save("retrieval", {
        "k": K, "documents": len(dataset["documents"]), "passages": len(passages),
        "embedding": settings.EMBEDDING_MODEL, "reranker": settings.RERANK_PROVIDER,
        "dense_k": settings.DENSE_TOP_K,
        "sparse_k": settings.SPARSE_TOP_K, "rrf_constant": settings.RRF_K,
        "cold_index_ms": index_ms, "first_query_ms": {n: t for n, (_, t) in first.items()},
        "first_rerank_ms": first_rerank, "rerank_stage": summary([r["rerank_ms"] for r in rows]),
        "summary": aggregate, "queries": rows
    })
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    logging.disable(logging.INFO)
    with isolated():
        from app.rag import vector_store
        ids = list(json.loads((ROOT / "golden_dataset.json").read_text(encoding="utf-8"))["documents"])
        with patch.object(vector_store, "active_documents", return_value=ids):
            try:
                run()
            finally:
                vector_store.delete_workspace_vectors(WORKSPACE)
