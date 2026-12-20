"""
This file implements the Supervisor Agent of NEXORA.
It analyzes research queries using an LLM and generates
validated task plans for specialized worker agents.
"""

import re
from typing import Literal
from time import perf_counter

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from app.agents.models import (
    ResearchPlan,
    ResearchTask
)

from app.agents.search_queries import academic_only, keywords, paper_query
from app.services.llm import get_text_llm
from app.config import settings

from app.prompts.supervisor import SUPERVISOR_PROMPT

from app.utils.logger import get_logger


logger = get_logger(__name__)
_PEER_REVIEW = re.compile(r"\bpeer[\s‐‑–-]*review", re.I)


def create_research_plan(
    query: str,
    mode: Literal["quick", "deep"] = "quick",
    workspace_id: str | None = None,
    documents_available: bool = False
) -> ResearchPlan:
    """Generate a structured research plan."""

    start_time = perf_counter()

    logger.info(
        "Supervisor Agent started research planning"
    )

    only_academic = academic_only(query)
    target = paper_query(query)
    allow_peer_filter = bool(_PEER_REVIEW.search(query))
    model = get_text_llm()

    # Configure the LLM to return a Pydantic object
    structured_model = model.with_structured_output(
        ResearchPlan,
        method="json_schema"
    )

    has_documents = bool(
        workspace_id and documents_available
    )

    maximum_tasks = min(settings.MAX_RESEARCH_TASKS, 2 if mode == "quick" else 6)

    messages = [

        SystemMessage(
            content=SUPERVISOR_PROMPT
        ),

        HumanMessage(
            content=f"""
Research query: {query}

Research mode: {mode}

Uploaded documents available: {has_documents}

Maximum allowed tasks: {maximum_tasks}
"""
        )
    ]

    try:

        plan = structured_model.invoke(messages)

        if not isinstance(plan, ResearchPlan):

            raise ValueError(
                "Invalid research plan returned."
            )

        if not allow_peer_filter:
            if _PEER_REVIEW.search(plan.objective):
                plan.objective = query
            if _PEER_REVIEW.search(plan.reasoning):
                plan.reasoning = "Use the requested source types to answer the research question."

        valid_tasks = []

        seen_tasks = set()

        for task in plan.tasks:

            # Prevent invalid document-related delegation
            if (
                task.agent in ("document", "multimodal")
                and not has_documents
            ):
                continue

            if only_academic and task.agent != "academic":
                continue
            if not allow_peer_filter:
                if _PEER_REVIEW.search(task.objective):
                    task.objective = query
                if _PEER_REVIEW.search(task.query):
                    task.query = query
            if task.agent == "academic":
                task.query = target or paper_query(task.query) or keywords(task.query)
            elif task.agent == "web":
                task.query = keywords(task.query)
            if len(task.query) < 3:
                continue

            # Prevent duplicate research tasks
            task_key = (
                task.agent,
                " ".join(task.query.lower().split())
            )

            if task_key in seen_tasks:

                continue

            seen_tasks.add(task_key)

            valid_tasks.append(task)

            if len(valid_tasks) >= maximum_tasks:

                break

        if not valid_tasks:

            raise ValueError(
                "Supervisor generated no valid tasks."
            )

        plan.tasks = valid_tasks

        logger.info(
            "Supervisor generated %s tasks in %.3f seconds",
            len(plan.tasks),
            perf_counter() - start_time
        )

        return plan

    except Exception as error:

        logger.warning(
            "Supervisor planning failed: %s",
            type(error).__name__
        )

        # Deterministic fallback if LLM planning fails
        fallback_agent = "document" if has_documents else "web"
        if only_academic:
            fallback_agent = "academic"

        fallback_tasks = [

            ResearchTask(
                agent=fallback_agent,
                query=(target or query) if only_academic else query,
                objective="Collect relevant evidence"
            )
        ]

        if mode == "deep" and not only_academic:

            fallback_tasks.append(

                ResearchTask(
                    agent="academic",
                    query=query,
                    objective="Collect academic evidence"
                )
            )

        return ResearchPlan(
            objective=query,
            tasks=fallback_tasks[:maximum_tasks],
            reasoning=(
                "Fallback research plan generated because "
                "LLM-based planning was unavailable."
            )
        )