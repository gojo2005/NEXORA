"""
This file implements the Academic Research Agent of NEXORA.
It retrieves scientific papers using arXiv and converts paper
metadata and abstracts into standardized research evidence.
"""

import re
from time import perf_counter

from app.agents.models import (
    ResearchTask,
    ResearchEvidence,
    AgentResult
)

from app.agents.search_queries import (
    arxiv_id, keywords, paper_author, paper_title, substantive, topic_overlap
)
from app.tools.arxiv import search_arxiv

from app.utils.logger import get_logger


logger = get_logger(__name__)

MAX_ACADEMIC_EVIDENCE = 8

MAX_ABSTRACT_LENGTH = 8000


def _normalized(title: str) -> str:
    return " ".join(re.findall(r"\w+", title.casefold()))


def _search_papers(text: str) -> tuple[str, list[dict]]:
    """Prefer an ID or a title phrase. Never substitute a similarly titled paper."""
    identifier = arxiv_id(text)
    title = paper_title(text)
    author = paper_author(text)
    terms = keywords(title or text, limit=6)
    if identifier:
        searches = [f"arXiv:{identifier}"]
    elif title:
        exact = f'ti:"{title}"'
        searches = [exact + (f" AND au:{author}" if author else "")]
        if terms:
            searches.append(" AND ".join(f"ti:{term}" for term in terms.split()))
    else:
        searches = [terms]

    for query in searches:
        if not query:
            continue
        results = search_arxiv.invoke({"query": query})
        if not isinstance(results, list):
            raise ValueError("Invalid academic search response.")
        matches = []
        for paper in results:
            if not isinstance(paper, dict):
                continue
            if paper.get("error"):
                return query, [paper]
            name = paper.get("title") or ""
            abstract = (paper.get("abstract") or paper.get("summary") or paper.get("content") or "")
            url = paper.get("url") or paper.get("entry_id") or paper.get("link")
            if not url or not substantive(name, abstract):
                continue
            if identifier:
                found = arxiv_id(url)
                if found != identifier and re.sub(r"v\d+$", "", found) != identifier:
                    continue
            elif title:
                if _normalized(name) != _normalized(title):
                    continue
                if author and paper.get("authors") and not any(
                    author.casefold() in re.findall(r"[\w-]+", person.casefold())
                    for person in paper["authors"]
                ):
                    continue
            elif not topic_overlap(terms, name, abstract):
                continue
            matches.append({**paper, "abstract": abstract.strip(), "url": url})
        if matches:
            return query, matches
    return searches[-1], []


def run_academic_agent(
    task: ResearchTask
) -> AgentResult:
    """Execute a delegated academic research task."""

    start_time = perf_counter()

    logger.info(
        "Academic Research Agent started: %s",
        task.task_id
    )

    evidence = []
    errors = []
    seen_papers = set()
    search_query = task.query

    try:
        search_query, results = _search_papers(task.query)

        # ==========================================
        # Step 2: Process retrieved research papers
        # ==========================================

        for paper in results:

            if paper.get("error"):

                errors.append(
                    str(paper["error"])
                )

                continue

            title = paper["title"]
            abstract = paper["abstract"]
            url = paper["url"]

            # ==========================================
            # Step 3: Remove duplicate papers
            # ==========================================

            paper_key = url.rstrip("/")

            if paper_key in seen_papers:
                continue

            seen_papers.add(paper_key)

            # ==========================================
            # Step 4: Preserve academic metadata
            # ==========================================

            authors = paper.get(
                "authors", []
            )

            published = (
                paper.get("published")
                or paper.get("published_date")
            )

            pdf_url = paper.get(
                "pdf_url"
            )

            # ==========================================
            # Step 5: Create standardized evidence
            # ==========================================

            evidence.append(

                ResearchEvidence(
                    source_type="arxiv",
                    title=title,
                    content=abstract[
                        :MAX_ABSTRACT_LENGTH
                    ],
                    url=url,
                    metadata={
                        "task_id": task.task_id,
                        "authors": authors,
                        "published": (
                            str(published)
                            if published
                            else None
                        ),
                        "pdf_url": pdf_url,
                        "evidence_scope": "abstract",
                        "peer_review_verified": False
                    }
                )
            )

            if len(evidence) >= MAX_ACADEMIC_EVIDENCE:
                break

    except Exception as error:

        logger.warning(
            "Academic research failed: %s",
            type(error).__name__
        )

        errors.append(
            f"Academic search: "
            f"{type(error).__name__}"
        )

    # ==========================================
    # Step 6: Determine execution status
    # ==========================================

    if not evidence:

        execution_status = "failed"

        if not errors:

            errors.append(
                "No relevant academic papers found."
            )

    elif errors:

        execution_status = "partial"

    else:

        execution_status = "completed"

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Academic Agent collected %s papers "
        "in %.3f seconds",
        len(evidence),
        elapsed_time
    )

    # ==========================================
    # Step 7: Return standardized agent result
    # ==========================================

    return AgentResult(
        task_id=task.task_id,
        agent="academic",
        query=search_query,
        status=execution_status,
        evidence=evidence,
        summary=(
            f"Collected {len(evidence)} "
            "academic research papers."
        ),
        errors=errors,
        execution_time_seconds=round(
            elapsed_time, 3
        )
    )