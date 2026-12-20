"""
This file defines executable LangGraph nodes for NEXORA.
It connects research initialization, planning, worker agents
and synthesis with real-time progress streaming.
"""

import re
from uuid import uuid4
from time import perf_counter
from threading import RLock

from app.graph.state import (
    ResearchState,
    WorkerState
)

from app.agents.models import (
    AgentResult,
    ResearchPlan,
    ResearchTask
)

from app.agents.supervisor import create_research_plan
from app.agents.search_queries import academic_only
from app.agents.web_agent import run_web_agent
from app.agents.academic_agent import run_academic_agent
from app.agents.document_agent import run_document_agent
from app.agents.multimodal_agent import run_multimodal_agent
from app.agents.synthesizer import synthesize_research

from app.rag.references import extract_requested_pages, figure_labels, table_labels
from app.storage.database import database_session
from app.config import settings

from app.streaming.progress import emit_progress
from app.streaming.models import EventType

from app.utils.logger import get_logger


logger = get_logger(__name__)

# Serialize document research operations.
_document_research_lock = RLock()


# ==========================================
# Node 1: Research Initialization
# ==========================================

def initialize_research_node(
    state: ResearchState
) -> dict:
    """Initialize research execution and workspace context."""

    research_id = state.get(
        "research_id"
    ) or str(uuid4())

    workspace_id = state.get("workspace_id")

    documents_available = False

    errors = []

    started_at = perf_counter()

    logger.info(
        "Initializing research: %s",
        research_id
    )

    if workspace_id:

        try:

            with database_session() as connection:

                workspace = connection.execute(
                    """
                    SELECT id
                    FROM workspaces
                    WHERE id = ?
                    """,
                    (workspace_id,)
                ).fetchone()

                if workspace is None:

                    errors.append(
                        "Requested workspace does not exist."
                    )

                    return {
                        "research_id": research_id,
                        "started_at": started_at,
                        "documents_available": False,
                        "status": "failed",
                        "errors": errors
                    }

                document = connection.execute(
                    """
                    SELECT id
                    FROM documents
                    WHERE workspace_id = ?
                    AND status IN ('completed', 'partial')
                    LIMIT 1
                    """,
                    (workspace_id,)
                ).fetchone()

                documents_available = (
                    document is not None
                )

        except Exception as error:

            logger.warning(
                "Workspace initialization failed: %s",
                type(error).__name__
            )

            errors.append(
                "Unable to verify workspace availability."
            )

            return {
                "research_id": research_id,
                "started_at": started_at,
                "documents_available": False,
                "status": "failed",
                "errors": errors
            }

    return {
        "research_id": research_id,
        "mode": state.get("mode", "quick"),
        "started_at": started_at,
        "documents_available": documents_available,
        "status": "planning",
        "errors": errors
    }


# ==========================================
# Node 2: Supervisor Node
# ==========================================

def _include_visual_task(plan: ResearchPlan, state: ResearchState) -> None:
    """Keep explicit figure requests and page numbers through planning and fallback."""
    query = state["query"]
    if not state.get("documents_available"):
        return
    pages, figures = extract_requested_pages(query), figure_labels(query)
    limit = min(settings.MAX_RESEARCH_TASKS, 6 if state.get("mode") == "deep" else 2)
    if table_labels(query):
        # Keep locators and filenames even if the planner paraphrased them away.
        document = next((task for task in plan.tasks if task.agent == "document"), None)
        if document:
            document.query = query
        else:
            plan.tasks.insert(0, ResearchTask(agent="document", query=query,
                                              objective="Retrieve the requested published tables"))
            del plan.tasks[limit:]
        for task in plan.tasks:
            if task.agent == "multimodal":
                task.query = query
    if pages or figures:
        for task in plan.tasks:
            if task.agent == "multimodal":
                task.query = query
            elif task.agent == "document":
                # Retain the delegated topic when the supervisor dropped a locator.
                task_pages = extract_requested_pages(task.query)
                anchors = [f"page {p}" for p in pages if p not in task_pages]
                anchors.extend(f"Figure {n}" for n in sorted(figures - figure_labels(task.query)))
                if anchors:
                    task.query = " ".join([*anchors, task.query])[:5000]
    if not re.search(
        r"\b(?:fig\.?\s*\d+|figures?|diagrams?|charts?|illustrations?|images?|plots?|"
        r"(?:the|this|that|these)\s+graphs?|graph\s+\d+)\b",
        query, re.IGNORECASE
    ):
        return
    for task in plan.tasks:
        if task.agent == "multimodal":
            return

    if limit == 1 and table_labels(query):
        return
    task = ResearchTask(agent="multimodal", query=query, objective="Inspect the requested PDF visuals")
    if len(plan.tasks) >= limit:
        # Favor keeping the document worker alongside the visual worker.
        index = next((i for i in reversed(range(len(plan.tasks)))
                      if plan.tasks[i].agent != "document"), -1)
        plan.tasks[index] = task
    else:
        plan.tasks.append(task)


def supervisor_node(
    state: ResearchState
) -> dict:
    """Generate and stream the research execution plan."""

    logger.info(
        "Supervisor node started: %s",
        state["research_id"]
    )

    emit_progress(
        research_id=state["research_id"],
        event_type=EventType.PLANNING_STARTED,
        message="Supervisor is analyzing the research query.",
        progress=10
    )

    errors = []

    fallback_used = False

    try:

        plan = create_research_plan(
            query=state["query"],
            mode=state.get("mode", "quick"),
            workspace_id=state.get("workspace_id"),
            documents_available=state.get(
                "documents_available", False
            )
        )

    except Exception as error:

        logger.warning(
            "Supervisor node failed: %s",
            type(error).__name__
        )

        fallback_used = True

        primary_agent = (
            "document"
            if state.get("documents_available")
            else "web"
        )

        if academic_only(state["query"]):
            primary_agent = "academic"

        tasks = [
            ResearchTask(
                agent=primary_agent,
                query=state["query"],
                objective="Collect relevant research evidence"
            )
        ]

        if state.get("mode") == "deep" and primary_agent != "academic":

            tasks.append(
                ResearchTask(
                    agent="academic",
                    query=state["query"],
                    objective="Collect academic evidence"
                )
            )

        plan = ResearchPlan(
            objective=state["query"],
            tasks=tasks,
            reasoning="Graph-level fallback research plan."
        )

        errors.append(
            "Supervisor failed; fallback plan activated."
        )

    # Stream the final plan, including fallback plans.

    plan.tasks = plan.tasks[:settings.MAX_RESEARCH_TASKS]
    if not academic_only(state["query"]):
        _include_visual_task(plan, state)

    emit_progress(
        research_id=state["research_id"],
        event_type=EventType.PLAN_CREATED,
        message=f"Generated {len(plan.tasks)} research tasks.",
        progress=20,
        data={
            "plan": plan.model_dump(mode="json"),
            "total_tasks": len(plan.tasks),
            "fallback_used": fallback_used
        }
    )

    return {
        "plan": plan,
        "status": "researching",
        "errors": errors
    }


# ==========================================
# Shared Worker Streaming Utilities
# ==========================================

def emit_worker_started(
    state: WorkerState
) -> None:
    """Notify the client that an agent has started."""

    task = state["task"]

    emit_progress(
        research_id=state["research_id"],
        event_type=EventType.AGENT_STARTED,
        message=f"{task.agent.title()} agent started.",
        agent=task.agent,
        task_id=task.task_id,
        data={
            "query": task.query,
            "objective": task.objective
        }
    )


def emit_worker_finished(
    state: WorkerState,
    result: AgentResult
) -> None:
    """Notify the client about the final worker result."""

    task = state["task"]

    event_type = (
        EventType.AGENT_FAILED
        if result.status == "failed"
        else EventType.AGENT_COMPLETED
    )

    emit_progress(
        research_id=state["research_id"],
        event_type=event_type,
        message=(
            f"{task.agent.title()} agent finished "
            f"with status: {result.status}."
        ),
        agent=task.agent,
        task_id=task.task_id,
        data={
            "status": result.status,
            "evidence_count": len(result.evidence),
            "execution_time_seconds": (
                result.execution_time_seconds
            ),
            "warnings": result.warnings,
            "errors": result.errors
        }
    )


# ==========================================
# Shared Worker Failure Handler
# ==========================================

def create_failed_worker_result(
    state: WorkerState,
    error: Exception
) -> dict:
    """Convert unexpected worker errors into AgentResult."""

    task = state["task"]

    logger.warning(
        "Worker %s failed: %s",
        task.agent,
        type(error).__name__
    )

    result = AgentResult(
        task_id=task.task_id,
        agent=task.agent,
        query=task.query,
        status="failed",
        evidence=[],
        errors=[
            f"Worker execution failed: "
            f"{type(error).__name__}"
        ]
    )

    # Stream unexpected worker failures.

    emit_worker_finished(
        state=state,
        result=result
    )

    return {
        "agent_results": [result]
    }


# ==========================================
# Node 3: Web Research Node
# ==========================================

def web_node(
    state: WorkerState
) -> dict:
    """Execute the Web Research Agent."""

    emit_worker_started(state)

    try:

        task = state["task"]
        if re.search(r"\bwikipedia\b", state.get("original_query", ""), re.I):
            task = task.model_copy(update={"objective": state["original_query"]})
        result = run_web_agent(task=task)

        emit_worker_finished(
            state=state,
            result=result
        )

        return {
            "agent_results": [result]
        }

    except Exception as error:

        return create_failed_worker_result(
            state,
            error
        )


# ==========================================
# Node 4: Academic Research Node
# ==========================================

def academic_node(
    state: WorkerState
) -> dict:
    """Execute the Academic Research Agent."""

    emit_worker_started(state)

    try:

        result = run_academic_agent(
            task=state["task"]
        )

        emit_worker_finished(
            state=state,
            result=result
        )

        return {
            "agent_results": [result]
        }

    except Exception as error:

        return create_failed_worker_result(
            state,
            error
        )


# ==========================================
# Node 5: Document Research Node
# ==========================================

def document_node(
    state: WorkerState
) -> dict:
    """Execute document research using Hybrid RAG."""

    emit_worker_started(state)

    try:

        workspace_id = state.get("workspace_id")

        if not workspace_id:

            raise ValueError(
                "Workspace ID is required."
            )

        with _document_research_lock:

            result = run_document_agent(
                task=state["task"],
                workspace_id=workspace_id
            )

        emit_worker_finished(
            state=state,
            result=result
        )

        return {
            "agent_results": [result]
        }

    except Exception as error:

        return create_failed_worker_result(
            state,
            error
        )


# ==========================================
# Node 6: Multimodal Research Node
# ==========================================

def multimodal_node(
    state: WorkerState
) -> dict:
    """Execute visual research on relevant document images."""

    emit_worker_started(state)

    try:

        workspace_id = state.get("workspace_id")

        if not workspace_id:

            raise ValueError(
                "Workspace ID is required."
            )

        from app.services.visual_sources import (
            select_visual_sources
        )

        with _document_research_lock:

            visual_sources = select_visual_sources(
                query=state["task"].query,
                workspace_id=workspace_id
            )

        result = run_multimodal_agent(
            task=state["task"],
            visual_sources=visual_sources
        )

        emit_worker_finished(
            state=state,
            result=result
        )

        return {
            "agent_results": [result]
        }

    except Exception as error:

        return create_failed_worker_result(
            state,
            error
        )


# ==========================================
# Node 7: Synthesizer Node
# ==========================================

def synthesizer_node(
    state: ResearchState
) -> dict:
    """Combine worker results into a final research answer."""

    logger.info(
        "Synthesizer node started: %s",
        state["research_id"]
    )

    agent_results = state.get(
        "agent_results", []
    )

    # Preserve deterministic evidence ordering.

    plan = state.get("plan")

    if plan:

        task_order = {
            task.task_id: index
            for index, task in enumerate(plan.tasks)
        }

        agent_results = sorted(
            agent_results,
            key=lambda result: task_order.get(
                result.task_id,
                len(task_order)
            )
        )

    # Notify the client before answer generation.

    emit_progress(
        research_id=state["research_id"],
        event_type=EventType.SYNTHESIS_STARTED,
        message="Synthesizing collected research evidence.",
        progress=80,
        data={
            "total_agent_results": len(agent_results),
            "total_evidence": sum(
                len(result.evidence)
                for result in agent_results
            )
        }
    )

    if state.get("enable_streaming"):

        synthesis = synthesize_research(
            query=state["query"],
            agent_results=agent_results,
            mode=state.get("mode", "quick"),
            research_id=state["research_id"],
            enable_streaming=True
        )

    else:

        synthesis = synthesize_research(
            query=state["query"],
            agent_results=agent_results,
            mode=state.get("mode", "quick")
        )

    # Include graph-level warnings in final limitations.

    synthesis.limitations = list(
        dict.fromkeys(
            synthesis.limitations
            + state.get("errors", [])
        )
    )

    if (
        synthesis.status == "completed"
        and synthesis.limitations
    ):

        synthesis.status = "partial"

    execution_time = round(
        perf_counter() - state["started_at"],
        3
    )

    logger.info(
        "Research completed: %s | Status: %s | Time: %.3fs",
        state["research_id"],
        synthesis.status,
        execution_time
    )

    return {
        "synthesis": synthesis,
        "status": synthesis.status,
        "execution_time_seconds": execution_time
    }
