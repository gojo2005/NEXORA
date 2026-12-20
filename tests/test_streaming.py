"""Check incremental SSE delivery, graph failures and persisted terminal state."""

import asyncio
import json
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessageChunk
from starlette.requests import ClientDisconnect

from app.agents.models import AgentResult, ResearchEvidence, ResearchPlan, ResearchTask
from app.api.research import stream_research
from app.api.research import research
from app.graph import nodes
from app.schemas import ResearchRequest
from app.storage.research import ResearchRepository
from app.streaming import transport
from app.streaming.encoder import create_event, encode_sse
from app.streaming.models import EventType, StreamingEvent


QUERY = "What does the evidence show?"


def decode(frame):
    event_id, name, data = frame.strip().splitlines()
    event = StreamingEvent.model_validate_json(data.removeprefix("data: "))
    assert event_id == f"id: {event.event_id}"
    assert name == f"event: {event.event_type.value}"
    return event


def test_serialization():
    event = create_event("id", EventType.RESEARCH_STARTED, message="A\nB — C")
    frame = encode_sse(event)
    assert frame.endswith("\n\n") and decode(frame) == event


@pytest.fixture
def providers(monkeypatch):
    tasks = [ResearchTask(agent="web", query=QUERY, objective="Collect data")]
    planner = Mock(return_value=ResearchPlan(objective=QUERY, reasoning="Compare", tasks=tasks))
    result = AgentResult(
        agent="web", query=QUERY, task_id=tasks[0].task_id, status="completed",
        evidence=[ResearchEvidence(source_type="web", title="Paper", content="Evidence")]
    )
    model = Mock()
    model.stream.side_effect = lambda messages: iter([AIMessageChunk(content="Finding [S1]")])
    monkeypatch.setattr(nodes, "create_research_plan", planner)
    monkeypatch.setattr(nodes, "run_web_agent", Mock(return_value=result))
    monkeypatch.setattr("app.agents.synthesizer.get_text_llm", lambda: model)
    return model


async def collect(refresh=False):
    response = await stream_research(ResearchRequest(query=QUERY, force_refresh=refresh))
    events = []
    async for frame in response.body_iterator:
        if frame.startswith(":"):
            continue
        event = decode(frame)
        events.append(event)
        if event.event_type in {"research_completed", "research_failed"}:
            record = ResearchRepository().get_by_id(event.research_id)
            assert record["status"] == event.data["status"]
            if "response" in event.data:
                assert json.loads(record["response_json"]) == event.data["response"]
    assert len({event.research_id for event in events}) == 1
    assert events[0].event_type == "research_started"
    assert [e for e in events if e.event_type in {"research_completed", "research_failed"}] == [events[-1]]
    return events


@pytest.mark.asyncio
async def test_incremental_delivery(providers, monkeypatch):
    release = Event()

    def generate(messages):
        yield AIMessageChunk(content="First ", additional_kwargs={"reasoning_content": "hidden"})
        if not release.wait(8):
            raise RuntimeError("Delivery stalled")
        yield AIMessageChunk(content=[
            {"type": "thinking", "thinking": "hidden"},
            {"type": "reasoning", "text": "hidden"},
            {"type": "tool_call", "text": "hidden"},
            {"type": "text", "text": "[S1] "}, "[S99]"
        ])

    providers.stream.side_effect = generate
    monkeypatch.setattr(transport, "HEARTBEAT_INTERVAL", 0.05)
    response = await stream_research(ResearchRequest(query=QUERY))
    events = []
    chunks = []
    try:
        async with asyncio.timeout(12):
            async for frame in response.body_iterator:
                if frame == ": heartbeat\n\n":
                    if chunks:
                        release.set()
                    continue
                event = decode(frame)
                events.append(event.event_type)
                if event.event_type == "answer_chunk":
                    assert event.data["provisional"] is True
                    chunks.append(event.data["text"])
                if event.event_type == "research_completed":
                    final = event.data["response"]
                    record = ResearchRepository().get_by_id(event.research_id)
                    assert json.loads(record["response_json"]) == final
        assert release.is_set()
    finally:
        release.set()
    assert events == [
        "research_started", "planning_started", "plan_created", "agent_started",
        "agent_completed", "synthesis_started", "answer_chunk", "answer_chunk",
        "research_completed"
    ]
    assert chunks == ["First ", "[S1] [S99]"]
    assert final["answer"] == "First [S1] [unverified citation]"
    assert final["citations"][0]["citation_id"] == "S1"
    assert final["status"] == "partial"


@pytest.mark.asyncio
async def test_stream_cache_and_refresh(providers):
    first = await collect()
    hit = await collect()
    assert [e.event_type for e in hit] == ["research_started", "cache_hit", "research_completed"]
    assert hit[-1].data["response"]["cached_from_research_id"] == first[-1].research_id
    providers.stream.assert_called_once()
    nodes.create_research_plan.assert_called_once()
    refreshed = await collect(refresh=True)
    assert not refreshed[-1].data["cache_hit"]
    assert providers.stream.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [True, False])
async def test_parallel_worker_failure(providers, monkeypatch, partial):
    plan = nodes.create_research_plan.return_value
    plan.tasks.append(ResearchTask(agent="academic", query=QUERY, objective="Compare"))
    barrier = Barrier(2, timeout=5)
    result = nodes.run_web_agent.return_value

    def worker(task):
        barrier.wait()
        if task.agent == "academic" or not partial:
            raise RuntimeError("Unavailable")
        return result

    monkeypatch.setattr(nodes, "run_web_agent", worker)
    monkeypatch.setattr(nodes, "run_academic_agent", worker)
    events = await collect()
    finished = [e for e in events if e.event_type in {"agent_completed", "agent_failed"}]
    assert [e.progress for e in finished] == [47.5, 75]
    assert len({e.task_id for e in finished}) == 2
    assert sum(e.event_type == "agent_failed" for e in finished) == (1 if partial else 2)
    assert not barrier.broken
    assert events[-1].event_type == ("research_completed" if partial else "research_failed")
    assert events[-1].data["status"] == ("partial" if partial else "failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True])
async def test_synthesis_fallback(providers, empty):
    def generate(messages):
        if empty:
            yield AIMessageChunk(content="")
            return
        yield AIMessageChunk(content="Unfinished")
        raise RuntimeError("private provider error")

    providers.stream.side_effect = generate
    events = await collect()
    chunks = [e.data["text"] for e in events if e.event_type == "answer_chunk"]
    assert chunks == ([] if empty else ["Unfinished"])
    final = events[-1].data["response"]
    assert final["status"] == "partial"
    assert "Evidence" in final["answer"] and "Unfinished" not in final["answer"]
    assert "private provider error" not in str(events)


@pytest.mark.asyncio
async def test_client_disconnect_during_send():
    response = await stream_research(ResearchRequest(query=QUERY))
    ids = []

    async def send(message):
        if message["type"] == "http.response.body":
            ids.append(decode(message["body"].decode()).research_id)
            raise OSError("Disconnected")

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, send)
    assert ResearchRepository().get_by_id(ids[0])["status"] == "failed"


@pytest.mark.asyncio
async def test_cancel_pending_graph(monkeypatch):
    entered = asyncio.Event()
    closed = asyncio.Event()

    async def stalled(state):
        try:
            entered.set()
            await asyncio.Event().wait()
            yield "final_state", state
        finally:
            closed.set()

    monkeypatch.setattr("app.services.streaming_research.stream_research_graph", stalled)
    response = await stream_research(ResearchRequest(query=QUERY))
    iterator = response.body_iterator
    started = decode(await anext(iterator))
    pending = asyncio.create_task(anext(iterator))
    await asyncio.wait_for(entered.wait(), 3)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert closed.is_set()
    assert ResearchRepository().get_by_id(started.research_id)["status"] == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_cancel_during_record_creation(streaming, monkeypatch):
    entered = Event()
    release = Event()
    finished = Event()
    original = ResearchRepository.create

    def delayed_create(self, **kwargs):
        entered.set()
        assert release.wait(5)
        record = original(self, **kwargs)
        finished.set()
        return record

    monkeypatch.setattr(ResearchRepository, "create", delayed_create)
    request = ResearchRequest(query=QUERY)
    if streaming:
        response = await stream_research(request)
        operation = anext(response.body_iterator)
    else:
        operation = research(request)
    task = asyncio.create_task(operation)
    assert await asyncio.to_thread(entered.wait, 3)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(finished.wait, 3)
    assert ResearchRepository().list_runs()[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_close_between_graph_events(monkeypatch):
    closed = asyncio.Event()

    async def graph(state):
        try:
            yield "event", create_event(state["research_id"], EventType.PLANNING_STARTED)
        finally:
            closed.set()

    monkeypatch.setattr("app.services.streaming_research.stream_research_graph", graph)
    response = await stream_research(ResearchRequest(query=QUERY))
    iterator = response.body_iterator
    await anext(iterator)
    assert decode(await anext(iterator)).event_type == "planning_started"
    await iterator.aclose()
    assert closed.is_set()
