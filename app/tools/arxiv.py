
"""
This file implements academic paper discovery for NEXORA.
It searches the arXiv repository and retrieves paper abstracts,
author information, publication dates and source links.
"""

from functools import lru_cache
from threading import Lock

import arxiv
from functools import partial

from langchain_core.tools import tool

from app.config import settings
from app.storage.redis_cache import cached_search
from app.utils.logger import get_logger


logger = get_logger(__name__)


_search_lock = Lock()


@lru_cache(maxsize=1)
def _client() -> arxiv.Client:
    # The client tracks the last request, including across keyword fallbacks.
    client = arxiv.Client(page_size=10, delay_seconds=3, num_retries=1)
    # arxiv.py 3.0 otherwise performs an unbounded requests.get.
    client._session.get = partial(client._session.get, timeout=settings.REQUEST_TIMEOUT)
    return client


@tool
@cached_search
def search_arxiv(query: str) -> list[dict]:
    """Search arXiv for relevant scientific and academic research papers."""

    logger.info("Starting academic paper search")

    results = []

    try:
        identifier = query[6:] if query.casefold().startswith("arxiv:") else ""
        search = arxiv.Search(
            query="" if identifier else query,
            id_list=[identifier] if identifier else [],
            max_results=1 if identifier else settings.MAX_SEARCH_RESULTS,
            sort_by=arxiv.SortCriterion.Relevance
        )
        with _search_lock:
            papers = list(_client().results(search))

        for paper in papers:

            results.append({
                "title": paper.title,
                "content": paper.summary,
                "authors": [
                    author.name
                    for author in paper.authors
                ],
                "published": paper.published.isoformat(),
                "url": paper.entry_id,
                "pdf_url": paper.pdf_url,
                "source_type": "arxiv"
            })

        return results

    except Exception as error:

        logger.warning(
            "arXiv search failed: %s",
            type(error).__name__
        )

        return [{
            "source_type": "arxiv",
            "error": "Academic search is temporarily unavailable."
        }]
