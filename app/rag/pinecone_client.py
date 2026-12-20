"""Single managed document index. Never provision additional indexes at runtime."""
from functools import lru_cache

from pinecone import Pinecone, RetryConfig

from app.config import settings

SCHEMA = {"fields": {
    "embedding": {"type": "dense_vector", "dimension": 1024, "metric": "cosine"},
    "body": {"type": "string", "full_text_search": {"language": "en"}},
}}


@lru_cache(maxsize=1)
def get_pinecone() -> Pinecone:
    if not settings.PINECONE_API_KEY:
        raise RuntimeError("Pinecone is not configured.")
    return Pinecone(api_key=settings.PINECONE_API_KEY.get_secret_value(), timeout=settings.REQUEST_TIMEOUT,
                    retry_config=RetryConfig(max_retries=1, max_wait=2))


@lru_cache(maxsize=1)
def initialize_collection():
    pc = get_pinecone()
    info = pc.indexes.describe(settings.PINECONE_INDEX)
    fields = info.schema.fields
    vector = fields.get("embedding")
    body = fields.get("body")
    if not (info.status.ready and info.host and getattr(vector, "dimension", None) == 1024
            and vector.metric == "cosine" and getattr(body, "full_text_search", None) is not None):
        raise RuntimeError("Pinecone index is not ready or has an incompatible schema.")
    return pc.index(host=info.host).documents


def provision() -> None:
    """Explicit one-time creation on the Starter region with on-demand capacity."""
    pc = get_pinecone()
    name = settings.PINECONE_INDEX
    indexes = list(pc.indexes.list())
    if not any(item.name == name for item in indexes):
        if len(indexes) >= 5:
            raise RuntimeError("Starter index limit reached.")
        pc.indexes.create(name=name, schema=SCHEMA, timeout=60,
                          deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
                          read_capacity={"mode": "OnDemand"})
    initialize_collection()


if __name__ == "__main__":
    try:
        provision()
        print("Pinecone index ready.")
    except Exception as exc:
        print("Pinecone setup failed", type(exc).__name__, getattr(exc, "status_code", None))
        raise SystemExit(1) from None
