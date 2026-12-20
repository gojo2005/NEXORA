"""
This file defines structured streaming events for NEXORA.
It standardizes real-time research progress, agent execution,
answer streaming and error notifications.
"""

from enum import Enum
from typing import Any
from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, Field


class EventType(str, Enum):
    """Supported research streaming events."""

    RESEARCH_STARTED = "research_started"

    CACHE_HIT = "cache_hit"

    PLANNING_STARTED = "planning_started"

    PLAN_CREATED = "plan_created"

    AGENT_STARTED = "agent_started"

    AGENT_COMPLETED = "agent_completed"

    AGENT_FAILED = "agent_failed"

    SYNTHESIS_STARTED = "synthesis_started"

    ANSWER_CHUNK = "answer_chunk"

    RESEARCH_COMPLETED = "research_completed"

    RESEARCH_FAILED = "research_failed"

    HEARTBEAT = "heartbeat"

    ERROR = "error"


class StreamingEvent(BaseModel):
    """Represent a single research streaming event."""

    event_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    research_id: str

    event_type: EventType

    timestamp: str = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        ).isoformat()
    )

    message: str = ""

    agent: str | None = None

    task_id: str | None = None

    progress: float | None = Field(
        default=None,
        ge=0,
        le=100
    )

    data: dict[str, Any] = Field(
        default_factory=dict
    )