"""
This file converts NEXORA streaming events into the
Server-Sent Events protocol understood by HTTP clients
and frontend applications.
"""

from app.streaming.models import (
    StreamingEvent,
    EventType
)


def encode_sse(
    event: StreamingEvent
) -> str:
    """Convert a structured event into SSE format."""

    payload = event.model_dump_json()

    return (
        f"id: {event.event_id}\n"
        f"event: {event.event_type.value}\n"
        f"data: {payload}\n\n"
    )


def create_event(
    research_id: str,
    event_type: EventType,
    message: str = "",
    agent: str | None = None,
    task_id: str | None = None,
    progress: float | None = None,
    data: dict | None = None
) -> StreamingEvent:
    """Create a standardized research event."""

    return StreamingEvent(
        research_id=research_id,
        event_type=event_type,
        message=message,
        agent=agent,
        task_id=task_id,
        progress=progress,
        data=data if data is not None else {}
    )


def create_heartbeat() -> str:
    """Keep an idle SSE connection alive."""

    return ": heartbeat\n\n"