"""
This file implements dynamic routing for the NEXORA graph.
It validates initialization status and delegates individual
research tasks to specialized workers using LangGraph Send.
"""

from langgraph.types import Send

from app.graph.state import (
    ResearchState,
    WorkerState
)

from app.utils.logger import get_logger


logger = get_logger(__name__)


# ==========================================
# Agent-to-Node Mapping
# ==========================================

AGENT_NODE_MAP = {
    "web": "web",
    "academic": "academic",
    "document": "document",
    "multimodal": "multimodal"
}


# ==========================================
# Route After Initialization
# ==========================================

def route_after_initialization(
    state: ResearchState
) -> str:
    """Determine whether research can proceed."""

    if state.get("status") == "failed":

        logger.warning(
            "Research initialization failed."
        )

        return "synthesizer"

    return "supervisor"


# ==========================================
# Dynamic Worker Task Routing
# ==========================================

def route_research_tasks(
    state: ResearchState
) -> list[Send] | str:
    """Dispatch research tasks to specialized workers."""

    plan = state.get("plan")

    if not plan or not plan.tasks:

        logger.warning(
            "No research tasks available."
        )

        return "synthesizer"

    dispatches = []

    # ==========================================
    # Create one Send object for each task
    # ==========================================

    for task in plan.tasks:

        node_name = AGENT_NODE_MAP.get(
            task.agent
        )

        if not node_name:

            logger.warning(
                "Unsupported research agent: %s",
                task.agent
            )

            continue

        # Document-based workers require an
        # eligible workspace with documents.

        if task.agent in {
            "document",
            "multimodal"
        }:

            if not (
                state.get("workspace_id")
                and state.get("documents_available")
            ):

                logger.warning(
                    "Skipping unavailable document worker."
                )

                continue

        # Build task-specific worker state.

        worker_state: WorkerState = {
            "research_id": state["research_id"],
            "task": task,
            "original_query": state["query"],
            "mode": state.get("mode", "quick"),
            "workspace_id": state.get("workspace_id")
        }

        # Dynamically dispatch the worker.

        dispatches.append(

            Send(
                node_name,
                worker_state
            )
        )

        logger.info(
            "Dispatched task %s to node %s",
            task.task_id,
            node_name
        )

    # If no valid workers remain, proceed to
    # synthesis for insufficient-evidence handling.

    if not dispatches:

        return "synthesizer"

    logger.info(
        "Dispatched %s research tasks",
        len(dispatches)
    )

    return dispatches