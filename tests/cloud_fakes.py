"""Deterministic Pinecone doubles for offline tests and process profiling."""
from types import SimpleNamespace


class Hit(dict):
    @property
    def id(self):
        return self["_id"]


class CloudIndex:
    def __init__(self):
        self.points = {}
        self.queries = []
        self.inference = self
        self.embeds = []

    def embed(self, *, model, inputs, parameters):
        assert model == "llama-text-embed-v2"
        self.embeds.append(parameters["input_type"])
        return SimpleNamespace(data=[SimpleNamespace(values=[0.1]*1024) for _ in inputs])

    def rerank(self, *, model, top_n, **kwargs):
        assert model == "bge-reranker-v2-m3"
        return SimpleNamespace(data=[SimpleNamespace(index=i, score=1/(i+1)) for i in range(top_n)])

    def upsert(self, namespace, documents):
        for doc in documents:
            assert len(doc["embedding"]) == 1024
            self.points[doc["_id"]] = Hit(doc, namespace=namespace)

    def fetch(self, namespace, ids, **kwargs):
        return SimpleNamespace(documents={i: self.points[i] for i in ids if i in self.points
                                          and self.points[i]["namespace"] == namespace})

    def matches(self, namespace, filters):
        for row in list(self.points.values()):
            if row["namespace"] == namespace and all(
                row[k] in v.get("$in", [v.get("$eq")]) for k, v in filters.items()
            ):
                yield row

    def search(self, *, namespace, score_by, top_k, filter, **kwargs):
        assert set(filter) == {"document_id", "tenant", "workspace_id"}
        self.queries.append("dense" if score_by[0]["type"] == "dense_vector" else "bm25")
        hits = list(self.matches(namespace, filter))[:top_k]
        for i, hit in enumerate(hits):
            hit.score = 1 / (i + 1)
        return SimpleNamespace(matches=hits)

    def delete(self, namespace, filter=None, delete_all=False):
        assert filter or delete_all
        for row in self.matches(namespace, filter or {}):
            del self.points[row.id]
