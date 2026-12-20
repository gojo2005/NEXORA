"""
This file constructs and compiles the LangGraph workflow of NEXORA.
It connects research planning, dynamic worker execution and
evidence synthesis with optional persistent checkpointing.
"""

from functools import lru_cache

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.checkpoint.base import (
    BaseCheckpointSaver
)

from app.graph.state import ResearchState

from app.graph.nodes import (
    initialize_research_node,
    supervisor_node,
    web_node,
    academic_node,
    document_node,
    multimodal_node,
    synthesizer_node
)

from app.graph.routing import (
    route_after_initialization,
    route_research_tasks
)

from app.utils.logger import get_logger


logger = get_logger(__name__)


# ==========================================
# Build Research Graph
# ==========================================

def build_research_graph(
    checkpointer: BaseCheckpointSaver | None = None
):
    """Build and compile the NEXORA research graph."""

    logger.info(
        "Building NEXORA research graph"
    )

    builder = StateGraph(
        ResearchState
    )

    # ==========================================
    # Register Graph Nodes
    # ==========================================

    builder.add_node(
        "initialize",
        initialize_research_node
    )

    builder.add_node(
        "supervisor",
        supervisor_node
    )

    builder.add_node(
        "web",
        web_node
    )

    builder.add_node(
        "academic",
        academic_node
    )

    builder.add_node(
        "document",
        document_node
    )

    builder.add_node(
        "multimodal",
        multimodal_node
    )

    builder.add_node(
        "synthesizer",
        synthesizer_node
    )

    # ==========================================
    # Graph Entry Point
    # ==========================================

    builder.add_edge(
        START,
        "initialize"
    )

    # ==========================================
    # Initialization Routing
    # ==========================================

    builder.add_conditional_edges(
        "initialize",
        route_after_initialization,
        {
            "supervisor": "supervisor",
            "synthesizer": "synthesizer"
        }
    )

    # ==========================================
    # Dynamic Worker Routing
    # ==========================================

    builder.add_conditional_edges(
        "supervisor",
        route_research_tasks,
        [
            "web",
            "academic",
            "document",
            "multimodal",
            "synthesizer"
        ]
    )

    # ==========================================
    # Worker Fan-In
    # ==========================================

    builder.add_edge(
        "web",
        "synthesizer"
    )

    builder.add_edge(
        "academic",
        "synthesizer"
    )

    builder.add_edge(
        "document",
        "synthesizer"
    )

    builder.add_edge(
        "multimodal",
        "synthesizer"
    )

    # ==========================================
    # Graph Exit Point
    # ==========================================

    builder.add_edge(
        "synthesizer",
        END
    )

    # ==========================================
    # Compile With Optional Checkpointing
    # ==========================================

    graph = builder.compile(
        checkpointer=checkpointer
    )

    logger.info(
        "Research graph compiled | Checkpointing: %s",
        checkpointer is not None
    )

    return graph


# ==========================================
# Cached Non-Persistent Graph
# ==========================================

@lru_cache(maxsize=1)
def get_research_graph():
    """Return the cached non-persistent research graph."""

    return build_research_graph()