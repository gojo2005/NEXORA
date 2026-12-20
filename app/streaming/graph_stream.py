"""
This file executes the LangGraph research workflow as an
asynchronous stream, exposing custom progress events and
graph state updates while maintaining SQLite checkpoints.
"""

from collections.abc import AsyncIterator
from contextlib import aclosing

from app.graph.workflow import build_research_graph

from app.graph.checkpoint import (
    get_async_checkpointer,
    create_thread_config
)

from app.graph.state import ResearchState

from app.streaming.models import StreamingEvent

from app.config import settings
from app.utils.logger import get_logger


logger = get_logger(__name__)


async def stream_research_graph(
    initial_state: ResearchState
) -> AsyncIterator[tuple[str, object]]:
    """Stream graph events and the final execution state."""

    research_id = initial_state["research_id"]

    config = create_thread_config(
        research_id=research_id,
        max_concurrency=settings.MAX_CONCURRENT_AGENTS,
        recursion_limit=20
    )

    async with get_async_checkpointer() as checkpointer:

        graph = build_research_graph(
            checkpointer=checkpointer
        )

        stream = graph.astream(
            initial_state,
            config=config,
            stream_mode=["updates", "custom"]
        )

        async with aclosing(stream):
            async for stream_mode, payload in stream:

                if stream_mode == "custom":

                    try:

                        event = StreamingEvent.model_validate(
                            payload
                        )

                    except ValueError:

                        logger.warning(
                            "Invalid streaming event received."
                        )

                        continue

                    yield "event", event

                elif stream_mode == "updates":

                    yield "update", payload

        # Retrieve the complete state after graph execution.
        snapshot = await graph.aget_state(config)

        final_state = dict(snapshot.values)

        yield "final_state", final_state