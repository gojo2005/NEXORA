"""Decode POST event streams without buffering the completed answer."""

import json
from collections.abc import Iterable, Iterator


class APIError(Exception):
    """Safe error message suitable for presentation in the studio."""


TERMINAL = {"research_completed", "research_failed", "error"}
EVENTS = TERMINAL | {
    "research_started", "cache_hit", "planning_started", "plan_created",
    "agent_started", "agent_completed", "agent_failed", "synthesis_started",
    "answer_chunk", "heartbeat"
}


def parse_events(lines: Iterable[str]) -> Iterator[dict]:
    """Yield complete SSE records. Discard incomplete frames at disconnect."""
    fields = {}
    data = []
    for line in lines:
        if line.startswith(":"):
            continue
        if line:
            key, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if key == "data":
                data.append(value)
            elif key in {"event", "id"}:
                fields[key] = value
            continue
        raw = "\n".join(data)
        name = fields.get("event")
        event_id = fields.get("id")
        data.clear()
        fields.clear()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict) or not isinstance(payload.get("data", {}), dict):
                raise ValueError
            kind = name or payload.get("event_type")
            if kind not in EVENTS or payload.get("event_type", kind) != kind:
                raise ValueError
            if kind == "answer_chunk" and not isinstance(payload.get("data", {}).get("text"), str):
                raise ValueError
            if kind.startswith("agent_") and not all(
                isinstance(payload.get(field), str) for field in ("agent", "task_id")
            ):
                raise ValueError
        except (ValueError, TypeError):
            yield {"event_type": "malformed"}
            continue
        if kind != "heartbeat":
            yield {**payload, "event_type": kind, "event_id": event_id or payload.get("event_id")}
        if kind in TERMINAL:
            return
    raise APIError("The stream ended before completion. Check the library before starting another run.")
