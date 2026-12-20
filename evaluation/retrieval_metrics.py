"""Binary relevance metrics for unique passage identifiers."""

from math import log2


def score(ranking: list[str], relevant: set[str], k: int) -> dict[str, float]:
    if k < 1 or not relevant:
        raise ValueError("Positive K and at least one relevant passage required.")
    seen = set()
    hits = []
    for rank, item in enumerate(ranking[:k], 1):
        if item in relevant and item not in seen:
            hits.append(rank)
        seen.add(item)

    def gain(ranks):
        return sum(1 / log2(rank + 1) for rank in ranks)

    return {
        "precision": len(hits) / k,
        "recall": len(hits) / len(relevant),
        "rr": 1 / hits[0] if hits else 0.0,
        "ndcg": gain(hits) / gain(range(1, min(k, len(relevant)) + 1))
    }
