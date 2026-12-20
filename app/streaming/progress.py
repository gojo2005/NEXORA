"""
This file provides progress event utilities for LangGraph nodes.
It emits real-time execution updates through LangGraph's
custom streaming channel.
"""

from langgraph.config import get_stream_writer

from app.streaming.models import EventType

from app.streaming.encoder import create_event


def emit_progress(
    research_id: str,
    event_type: EventType,
    message: str = "",
    agent: str | None = None,
    task_id: str | None = None,
    progress: float | None = None,
    data: dict | None = None
) -> None:
    """Emit a custom event from an executing graph node."""

    event = create_event(
        research_id=research_id,
        event_type=event_type,
        message=message,
        agent=agent,
        task_id=task_id,
        progress=progress,
        data=data
    )

    try:

        writer = get_stream_writer()

    except RuntimeError:

        # Allow nodes to execute outside streaming contexts.
        return

    writer(
        event.model_dump(mode="json")
    )