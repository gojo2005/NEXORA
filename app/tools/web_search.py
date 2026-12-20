
"""
This file implements live web search for NEXORA.
It retrieves relevant internet search results and provides
source URLs and snippets to the web research agent.
"""

from ddgs import DDGS

from langchain_core.tools import tool

from app.config import settings
from app.storage.redis_cache import cached_search
from app.utils.logger import get_logger


logger = get_logger(__name__)


@tool
@cached_search
def search_web(query: str) -> list[dict]:
    """Search the internet for relevant and recent information."""

    logger.info("Starting web search")

    try:
        with DDGS(
            timeout=settings.REQUEST_TIMEOUT
        ) as client:

            search_results = client.text(
                query,
                max_results=settings.MAX_SEARCH_RESULTS
            )

        results = []

        for item in search_results:

            results.append({
                "title": item.get("title", ""),
                "content": item.get("body", ""),
                "url": item.get("href", ""),
                "source_type": "web"
            })

        return results

    except Exception as error:

        logger.warning(
            "Web search failed: %s",
            type(error).__name__
        )

        return [{
            "source_type": "web",
            "error": "Web search is temporarily unavailable."
        }]
