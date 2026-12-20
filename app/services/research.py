"""
This file executes NEXORA research workflows with optional
persistent LangGraph checkpointing and controlled execution.
It supports both synchronous and asynchronous research.
"""

import asyncio

from uuid import uuid4
from time import perf_counter
from typing import Literal

from app.graph.state import ResearchState

from app.graph.workflow import (
    get_research_graph,
    build_research_graph
)

from app.graph.checkpoint import (
    get_sync_checkpointer,
    get_async_checkpointer,
    create_thread_config
)

from app.agents.models import SynthesisResult
from app.storage.research import ResearchRepository

from app.config import settings
from app.utils.logger import get_logger


logger = get_logger(__name__)



GRAPH_RECURSION_LIMIT = 20


async def create_research_record(
    repository: ResearchRepository,
    research_id: str,
    query: str,
    mode: Literal["quick", "deep"],
    workspace_id: str | None
) -> None:
    """Finish a dispatched SQLite insert before recording cancellation."""
    insert = asyncio.create_task(asyncio.to_thread(
        repository.create,
        research_id=research_id,
        query=query,
        mode=mode,
        workspace_id=workspace_id
    ))
    try:
        await asyncio.shield(insert)
    except asyncio.CancelledError:
        # Cancelling the caller cannot stop an insert already running in a thread.
        await insert
        await asyncio.to_thread(
            repository.mark_failed, research_id, "Research cancelled during creation."
        )
        raise


def create_initial_state(
    query: str,
    mode: Literal["quick", "deep"] = "quick",
    workspace_id: str | None = None,
    research_id: str | None = None
) -> ResearchState:

    query = query.strip()

    if not 3 <= len(query) <= 5000:

        raise ValueError(
            "Query must contain between 3 and 5000 characters."
        )

    if mode not in {"quick", "deep"}:

        raise ValueError("Invalid research mode.")

    return {
        "research_id": research_id or str(uuid4()),
        "query": query,
        "mode": mode,
        "workspace_id": workspace_id,
        "documents_available": False,
        "agent_results": [],
        "errors": [],
        "status": "pending"
    }


def get_execution_config(
    research_id: str | None = None
) -> dict:

    if research_id:

        return create_thread_config(
            research_id=research_id,
            max_concurrency=settings.MAX_CONCURRENT_AGENTS,
            recursion_limit=GRAPH_RECURSION_LIMIT
        )

    return {
        "max_concurrency": settings.MAX_CONCURRENT_AGENTS,
        "recursion_limit": GRAPH_RECURSION_LIMIT
    }


def create_failure_state(
    initial_state: ResearchState,
    error: Exception,
    started_at: float
) -> ResearchState:

    logger.error(
        "Research execution failed: %s | %s",
        initial_state["research_id"],
        type(error).__name__
    )

    error_message = (
        f"Research workflow failed: {type(error).__name__}"
    )

    elapsed_time = round(
        perf_counter() - started_at,
        3
    )

    return {
        **initial_state,
        "status": "failed",
        "errors": [error_message],
        "execution_time_seconds": elapsed_time,
        "synthesis": SynthesisResult(
            answer=(
                "The research workflow could not "
                "complete successfully."
            ),
            limitations=[error_message],
            status="failed",
            execution_time_seconds=elapsed_time
        )
    }


# ==========================================
# Synchronous Research Execution
# ==========================================

def execute_research(
    query: str,
    mode: Literal["quick", "deep"] = "quick",
    workspace_id: str | None = None,
    research_id: str | None = None,
    enable_checkpointing: bool = False
) -> ResearchState:

    initial_state = create_initial_state(
        query=query,
        mode=mode,
        workspace_id=workspace_id,
        research_id=research_id
    )

    started_at = perf_counter()

    try:

        if enable_checkpointing:

            with get_sync_checkpointer() as checkpointer:

                graph = build_research_graph(
                    checkpointer=checkpointer
                )

                return graph.invoke(
                    initial_state,
                    config=get_execution_config(
                        initial_state["research_id"]
                    )
                )

        graph = get_research_graph()

        return graph.invoke(
            initial_state,
            config=get_execution_config()
        )

    except Exception as error:

        return create_failure_state(
            initial_state,
            error,
            started_at
        )


# ==========================================
# Asynchronous Research Execution
# ==========================================

async def aexecute_research(
    query: str,
    mode: Literal["quick", "deep"] = "quick",
    workspace_id: str | None = None,
    research_id: str | None = None,
    enable_checkpointing: bool = False
) -> ResearchState:

    initial_state = create_initial_state(
        query=query,
        mode=mode,
        workspace_id=workspace_id,
        research_id=research_id
    )

    started_at = perf_counter()

    try:

        if enable_checkpointing:

            async with get_async_checkpointer() as checkpointer:

                graph = build_research_graph(
                    checkpointer=checkpointer
                )

                return await graph.ainvoke(
                    initial_state,
                    config=get_execution_config(
                        initial_state["research_id"]
                    )
                )

        graph = get_research_graph()

        return await graph.ainvoke(
            initial_state,
            config=get_execution_config()
        )

    except Exception as error:

        return create_failure_state(
            initial_state,
            error,
            started_at
        )
