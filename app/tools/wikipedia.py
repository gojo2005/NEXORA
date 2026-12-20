
"""
This file implements the Wikipedia research tool for NEXORA.
It retrieves general knowledge and background information
that specialized research agents can use as source material.
"""

import httpx

from langchain_core.tools import tool

from app.config import settings
from app.storage.redis_cache import cached_search
from app.utils.logger import get_logger


logger = get_logger(__name__)


@tool
@cached_search
def search_wikipedia(query: str) -> list[dict]:
    """Search Wikipedia for general knowledge and background information."""

    logger.info("Starting Wikipedia search")

    try:
        # Fetch ranked introductions in a single bounded HTTPS request.
        response = httpx.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query", "generator": "search", "gsrsearch": query,
                "gsrlimit": min(10, settings.MAX_SEARCH_RESULTS),
                "prop": "extracts|info", "inprop": "url", "exintro": 1,
                "explaintext": 1, "exlimit": "max", "exchars": 1200,
                "format": "json", "formatversion": 2,
            },
            headers={"User-Agent": "NEXORA/1.0 (local research assistant)"},
            timeout=min(8, settings.REQUEST_TIMEOUT),
        )
        response.raise_for_status()
        payload = response.json()
        if "error" in payload:
            raise RuntimeError("Wikipedia API error")
        pages = payload.get("query", {}).get("pages", [])
        return [
            {"title": page["title"], "content": page["extract"], "url": page["fullurl"],
             "source_type": "wikipedia"}
            for page in sorted(pages, key=lambda item: item.get("index", 0))
            if page.get("title") and page.get("extract") and page.get("fullurl")
        ]
    except Exception as error:
        logger.warning(
            "Wikipedia search failed: %s (HTTP %s)",
            type(error).__name__, getattr(getattr(error, "response", None), "status_code", "-")
        )
        return [{
            "source_type": "wikipedia",
            "error": "Wikipedia search is temporarily unavailable."
        }]
