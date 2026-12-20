"""
This file implements the Web Research Agent of NEXORA.
It collects internet and Wikipedia evidence, normalizes search
results, removes duplicates and handles individual tool failures.
"""

import re
from time import perf_counter
from urllib.parse import urlsplit

from app.agents.models import (
    ResearchTask,
    ResearchEvidence,
    AgentResult
)

from app.agents.search_queries import keywords, substantive, topic_overlap
from app.tools.web_search import search_web
from app.tools.wikipedia import search_wikipedia

from app.utils.logger import get_logger


logger = get_logger(__name__)

MAX_WEB_EVIDENCE = 10

MAX_CONTENT_LENGTH = 6000


def run_web_agent(
    task: ResearchTask
) -> AgentResult:
    """Execute a delegated web research task."""

    start_time = perf_counter()

    logger.info(
        "Web Research Agent started: %s",
        task.task_id
    )

    evidence = []

    errors = []
    wiki_errors = []
    warnings = []
    wiki_required = bool(re.search(r"\bwikipedia\b", f"{task.query} {task.objective}", re.I))

    seen_sources = set()

    search_terms = keywords(task.query)
    tools = [
        ("web", search_web),
        ("wikipedia", search_wikipedia)
    ]

    # ==========================================
    # Step 1: Execute available search tools
    # ==========================================

    for source_type, tool in tools:
        issues = wiki_errors if source_type == "wikipedia" else errors
        if not search_terms:
            break

        try:

            results = tool.invoke(
                {"query": search_terms if source_type == "web" else keywords(search_terms, limit=6)}
            )

            if not isinstance(results, list):

                issues.append(
                    f"{source_type}: Invalid tool response."
                )

                continue

            if not results:

                issues.append(
                    f"{source_type}: No results returned."
                )

                continue

            # ==========================================
            # Step 2: Process individual search results
            # ==========================================

            for result in results:

                if not isinstance(result, dict):
                    continue

                if result.get("error"):

                    issues.append(
                        f"{source_type}: {result['error']}"
                    )

                    continue

                title = str(
                    result.get("title")
                    or ""
                )

                content = str(
                    result.get("content")
                    or result.get("summary")
                    or result.get("snippet")
                    or ""
                ).strip()

                url = (
                    result.get("url")
                    or result.get("link")
                )

                if not isinstance(url, str) or not substantive(title, content):
                    continue
                try:
                    parsed = urlsplit(url)
                except ValueError:
                    continue
                if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                    continue
                if not topic_overlap(search_terms, title, content):
                    continue

                # ==========================================
                # Step 3: Remove duplicate sources
                # ==========================================

                source_key = url.rstrip("/")

                if source_key in seen_sources:
                    continue

                seen_sources.add(source_key)

                # ==========================================
                # Step 4: Create standardized evidence
                # ==========================================

                evidence.append(

                    ResearchEvidence(
                        source_type=source_type,
                        title=title,
                        content=content[
                            :MAX_CONTENT_LENGTH
                        ],
                        url=url,
                        metadata={
                            "task_id": task.task_id,
                            "provider": result.get(
                                "provider",
                                source_type
                            )
                        }
                    )
                )

                if len(evidence) >= MAX_WEB_EVIDENCE:
                    break

        except Exception as error:

            logger.warning(
                "%s search failed: %s",
                source_type,
                type(error).__name__
            )

            issues.append(
                f"{source_type}: "
                f"{type(error).__name__}"
            )

        if len(evidence) >= MAX_WEB_EVIDENCE:
            break

    # ==========================================
    # Step 5: Determine execution status
    # ==========================================

    # Only a supplemental Wikipedia outage can be non-blocking. Require
    # corroboration across distinct web hosts after relevance checks and dedup.
    web = [item for item in evidence if item.source_type == "web"]
    hosts = {(urlsplit(item.url).hostname or "").removeprefix("www.") for item in web}
    snippets = {" ".join(item.content.casefold().split()) for item in web}
    if wiki_required and not wiki_errors and not any(item.source_type == "wikipedia" for item in evidence):
        wiki_errors.append("wikipedia: No relevant Wikipedia evidence found.")
    if not wiki_required and len(hosts) >= 2 and len(snippets) >= 2:
        warnings = wiki_errors
    else:
        errors.extend(wiki_errors)

    if not evidence:

        execution_status = "failed"
        if not errors:
            errors.append("No relevant web sources found.")

    elif errors:

        execution_status = "partial"

    else:

        execution_status = "completed"

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Web Agent collected %s sources in %.3f seconds",
        len(evidence),
        elapsed_time
    )

    # ==========================================
    # Step 6: Return standardized agent result
    # ==========================================

    return AgentResult(
        task_id=task.task_id,
        agent="web",
        query=search_terms,
        status=execution_status,
        evidence=evidence,
        summary=(
            f"Collected {len(evidence)} "
            "web research sources."
        ),
        warnings=warnings,
        errors=errors,
        execution_time_seconds=round(
            elapsed_time, 3
        )
    )