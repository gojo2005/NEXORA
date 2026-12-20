"""
This file coordinates persistent streaming research execution.
It connects LangGraph streaming, response caching, SQLite
research history and real-time client notifications.
"""

import asyncio
from contextlib import aclosing

from uuid import uuid4
from time import perf_counter
from collections.abc import AsyncIterator, Callable

from app.schemas import ResearchRequest, ResearchResponse

from app.graph.state import ResearchState

from app.services.research import create_initial_state, create_research_record

from app.services.cache import (
    ResearchCacheService,
    generate_cache_key
)

from app.storage.research import ResearchRepository

from app.streaming.graph_stream import stream_research_graph

from app.streaming.models import (
    StreamingEvent,
    EventType
)

from app.streaming.encoder import create_event

from app.utils.logger import get_logger


logger = get_logger(__name__)


class StreamingResearchService:
    """Coordinate persistent real-time research execution."""

    def __init__(self):

        self.repository = ResearchRepository()

        self.cache_service = ResearchCacheService()

    # ==========================================
    # Cache Lookup
    # ==========================================

    async def _get_cached_response(
        self,
        cache_key: str
    ) -> ResearchResponse | None:

        try:

            return await asyncio.to_thread(
                self.cache_service.get_cached_response,
                cache_key
            )

        except Exception:

            logger.error(
                "Streaming cache lookup failed."
            )

            return None

    # ==========================================
    # Cache Storage
    # ==========================================

    async def _cache_response(
        self,
        cache_key: str,
        response: ResearchResponse
    ) -> None:

        if not response.is_cacheable():

            return

        try:

            current_key = await asyncio.to_thread(
                generate_cache_key,
                query=response.query,
                mode=response.mode,
                workspace_id=response.workspace_id
            )

            # Avoid caching results when documents changed
            # during research execution.

            if current_key != cache_key:

                logger.warning(
                    "Workspace changed during research. "
                    "Skipping cache storage."
                )

                return

            await asyncio.to_thread(
                self.cache_service.cache_response,
                cache_key=cache_key,
                response=response
            )

        except Exception:

            logger.error(
                "Streaming cache storage failed."
            )

    # ==========================================
    # Prepare Cached Response
    # ==========================================

    def _prepare_cached_response(
        self,
        cached_response: ResearchResponse,
        research_id: str,
        started_at: float
    ) -> ResearchResponse:

        original_id = cached_response.research_id

        response = cached_response.model_copy(
            deep=True
        )

        response.research_id = research_id

        response.cache_hit = True

        response.cached_from_research_id = original_id

        # No agents executed during this cache hit.

        response.agents_used = []

        response.agent_executions = []

        response.metrics.total_tasks = 0

        response.metrics.completed_tasks = 0

        response.metrics.partial_tasks = 0

        response.metrics.failed_tasks = 0

        response.metrics.execution_time_seconds = round(
            perf_counter() - started_at,
            3
        )

        return response

    # ==========================================
    # Persist Research Response
    # ==========================================

    async def _save_response(
        self,
        response: ResearchResponse
    ) -> None:

        saved = await asyncio.to_thread(
            self.repository.save_response,
            response=response,
            cache_hit=response.cache_hit,
            cached_from_research_id=(
                response.cached_from_research_id
            )
        )

        if not saved:

            raise RuntimeError(
                "Unable to persist streaming response."
            )

    # ==========================================
    # Persist Research Failure
    # ==========================================

    async def _mark_failed(
        self,
        research_id: str,
        message: str,
        started_at: float
    ) -> None:

        try:

            await asyncio.to_thread(
                self.repository.mark_failed,
                research_id=research_id,
                error_message=message,
                execution_time_seconds=round(
                    perf_counter() - started_at,
                    3
                )
            )

        except Exception:

            logger.error(
                "Unable to persist streaming failure."
            )

    # ==========================================
    # Terminal Research Event
    # ==========================================

    def _completion_event(
        self,
        response: ResearchResponse
    ) -> StreamingEvent:

        failed = response.status == "failed"

        return create_event(
            research_id=response.research_id,
            event_type=(
                EventType.RESEARCH_FAILED
                if failed
                else EventType.RESEARCH_COMPLETED
            ),
            message=(
                "Research execution failed."
                if failed
                else "Research execution finished."
            ),
            progress=100,
            data={
                "status": response.status,
                "cache_hit": response.cache_hit,
                "response": response.model_dump(
                    mode="json"
                )
            }
        )

    # ==========================================
    # Main Streaming Execution
    # ==========================================

    async def stream(
        self,
        request: ResearchRequest,
        response_builder: Callable[
            [ResearchState],
            ResearchResponse
        ]
    ) -> AsyncIterator[StreamingEvent]:

        research_id = str(uuid4())

        started_at = perf_counter()

        record_created = False

        query = request.query.strip()

        try:

            # Validate workspace and generate cache key.

            cache_key = await asyncio.to_thread(
                generate_cache_key,
                query=query,
                mode=request.mode,
                workspace_id=request.workspace_id
            )

            # Create persistent research history record.

            await create_research_record(
                self.repository,
                research_id=research_id,
                query=query,
                mode=request.mode,
                workspace_id=request.workspace_id
            )

            record_created = True

            marked_running = await asyncio.to_thread(
                self.repository.mark_running,
                research_id
            )

            if not marked_running:

                raise RuntimeError(
                    "Unable to initialize streaming research."
                )

            yield create_event(
                research_id=research_id,
                event_type=EventType.RESEARCH_STARTED,
                message="Research execution initialized.",
                progress=0,
                data={
                    "query": query,
                    "mode": request.mode,
                    "workspace_id": request.workspace_id
                }
            )

            # ==========================================
            # Check Existing Cache
            # ==========================================

            cached_response = None

            if not request.force_refresh:

                cached_response = (
                    await self._get_cached_response(
                        cache_key
                    )
                )

            if cached_response is not None:

                response = self._prepare_cached_response(
                    cached_response=cached_response,
                    research_id=research_id,
                    started_at=started_at
                )

                await self._save_response(response)

                yield create_event(
                    research_id=research_id,
                    event_type=EventType.CACHE_HIT,
                    message="Retrieved cached research response.",
                    progress=90,
                    data={
                        "cached_from_research_id": (
                            response.cached_from_research_id
                        )
                    }
                )

                yield self._completion_event(response)

                return

            # ==========================================
            # Initialize LangGraph State
            # ==========================================

            initial_state = create_initial_state(
                query=query,
                mode=request.mode,
                workspace_id=request.workspace_id,
                research_id=research_id
            )
            initial_state["enable_streaming"] = True

            final_state = None

            total_tasks = 0

            finished_tasks = set()

            # ==========================================
            # Stream LangGraph Execution
            # ==========================================

            async with aclosing(stream_research_graph(initial_state)) as events:
                async for stream_type, payload in events:

                    if stream_type == "event":

                        event = payload

                        if event.event_type == (
                            EventType.PLAN_CREATED
                        ):

                            total_tasks = event.data.get(
                                "total_tasks",
                                0
                            )

                        elif event.event_type in {
                            EventType.AGENT_COMPLETED,
                            EventType.AGENT_FAILED
                        }:

                            if event.task_id:

                                finished_tasks.add(
                                    event.task_id
                                )

                            if total_tasks > 0:

                                event.progress = min(
                                    75,
                                    round(
                                        20 + (
                                            len(finished_tasks)
                                            / total_tasks
                                        ) * 55,
                                        2
                                    )
                                )

                        yield event

                    elif stream_type == "final_state":

                        final_state = payload

                    # Raw graph updates are not exposed
                    # directly to the client.

            # ==========================================
            # Build Final Research Response
            # ==========================================

            if final_state is None:

                raise RuntimeError(
                    "Graph did not return a final state."
                )

            response = response_builder(
                final_state
            )

            response.cache_hit = False

            response.cached_from_research_id = None

            response.metrics.execution_time_seconds = round(
                perf_counter() - started_at,
                3
            )

            # The persisted response is authoritative because chunks are provisional.

            await self._save_response(response)

            await self._cache_response(
                cache_key=cache_key,
                response=response
            )

            yield self._completion_event(response)

        # ==========================================
        # Handle Client Disconnection
        # ==========================================

        except (asyncio.CancelledError, GeneratorExit):

            if record_created:

                await self._mark_failed(
                    research_id=research_id,
                    message="Streaming research cancelled.",
                    started_at=started_at
                )

            raise

        # ==========================================
        # Handle Execution Errors
        # ==========================================

        except Exception as error:

            logger.error(
                "Streaming research failed: %s",
                research_id
            )

            message = (
                f"Streaming research failed: "
                f"{type(error).__name__}"
            )

            if record_created:

                await self._mark_failed(
                    research_id=research_id,
                    message=message,
                    started_at=started_at
                )

            yield create_event(
                research_id=research_id,
                event_type=EventType.RESEARCH_FAILED,
                message=message,
                data={
                    "status": "failed"
                }
            )
