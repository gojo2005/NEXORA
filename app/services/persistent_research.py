"""
This file coordinates persistent research execution in NEXORA.
It manages cache lookup, checkpointed graph execution,
research history and final response persistence.
"""

import asyncio

from uuid import uuid4
from time import perf_counter
from collections.abc import Callable

from app.schemas import (
    ResearchRequest,
    ResearchResponse
)

from app.graph.state import ResearchState

from app.services.research import aexecute_research, create_research_record

from app.services.cache import (
    ResearchCacheService,
    generate_cache_key
)

from app.storage.research import ResearchRepository

from app.utils.logger import get_logger


logger = get_logger(__name__)


class PersistentResearchService:

    def __init__(self):

        self.repository = ResearchRepository()

        self.cache_service = ResearchCacheService()

    # ==========================================
    # Persistent Research Execution
    # ==========================================

    async def execute(
        self,
        request: ResearchRequest,
        response_builder: Callable[
            [ResearchState],
            ResearchResponse
        ]
    ) -> ResearchResponse:

        started_at = perf_counter()

        research_id = str(uuid4())

        query = request.query.strip()

        # Generate the cache key before execution.
        # This also validates the requested workspace.

        cache_key = await asyncio.to_thread(
            generate_cache_key,
            query=query,
            mode=request.mode,
            workspace_id=request.workspace_id
        )

        # Create an independent history record
        # for every research request.

        await create_research_record(
            self.repository,
            research_id=research_id,
            query=query,
            mode=request.mode,
            workspace_id=request.workspace_id
        )

        try:

            marked_running = await asyncio.to_thread(
                self.repository.mark_running,
                research_id
            )

            if not marked_running:

                raise RuntimeError(
                    "Unable to initialize research execution."
                )

            # ==========================================
            # Cache Lookup
            # ==========================================

            cached_response = None

            if not request.force_refresh:

                try:

                    cached_response = await asyncio.to_thread(
                        self.cache_service.get_cached_response,
                        cache_key
                    )

                except Exception:

                    logger.error(
                        "Cache lookup failed. Continuing research."
                    )

            # ==========================================
            # Handle Cache Hit
            # ==========================================

            if cached_response is not None:

                original_research_id = (
                    cached_response.research_id
                )

                response = cached_response.model_copy(
                    deep=True
                )

                response.research_id = research_id

                response.query = query

                response.cache_hit = True

                response.cached_from_research_id = (
                    original_research_id
                )

                # No agents were executed for this request.

                response.agent_executions = []

                response.agents_used = []

                response.metrics.total_tasks = 0

                response.metrics.completed_tasks = 0

                response.metrics.partial_tasks = 0

                response.metrics.failed_tasks = 0

                response.metrics.execution_time_seconds = round(
                    perf_counter() - started_at,
                    3
                )

                saved = await asyncio.to_thread(
                    self.repository.save_response,
                    response=response,
                    cache_hit=True,
                    cached_from_research_id=(
                        original_research_id
                    )
                )

                if not saved:

                    raise RuntimeError(
                        "Unable to persist cached response."
                    )

                return response

            # ==========================================
            # Execute Persistent LangGraph Workflow
            # ==========================================

            final_state = await aexecute_research(
                query=query,
                mode=request.mode,
                workspace_id=request.workspace_id,
                research_id=research_id,
                enable_checkpointing=True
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

            # ==========================================
            # Persist Final Research Response
            # ==========================================

            saved = await asyncio.to_thread(
                self.repository.save_response,
                response=response
            )

            if not saved:

                raise RuntimeError(
                    "Unable to persist research response."
                )

            # ==========================================
            # Cache Completed Research
            # ==========================================

            if response.is_cacheable():

                try:

                    # Recheck document state before caching.
                    # Avoid caching results if the workspace
                    # changed during research execution.

                    current_cache_key = await asyncio.to_thread(
                        generate_cache_key,
                        query=query,
                        mode=request.mode,
                        workspace_id=request.workspace_id
                    )

                    if current_cache_key == cache_key:

                        await asyncio.to_thread(
                            self.cache_service.cache_response,
                            cache_key=cache_key,
                            response=response
                        )

                    else:

                        logger.warning(
                            "Workspace changed during research. "
                            "Skipping cache storage."
                        )

                except Exception:

                    logger.error(
                        "Cache storage failed. "
                        "Research response remains persisted."
                    )

            return response

        # ==========================================
        # Cancellation Handling
        # ==========================================

        except asyncio.CancelledError:

            await asyncio.to_thread(
                self.repository.mark_failed,
                research_id=research_id,
                error_message="Research execution cancelled.",
                execution_time_seconds=round(
                    perf_counter() - started_at,
                    3
                )
            )

            raise

        # ==========================================
        # Unexpected Failure Handling
        # ==========================================

        except Exception as error:

            logger.error(
                "Persistent research failed: %s",
                research_id
            )

            try:

                await asyncio.to_thread(
                    self.repository.mark_failed,
                    research_id=research_id,
                    error_message=(
                        f"Research failed: {type(error).__name__}"
                    ),
                    execution_time_seconds=round(
                        perf_counter() - started_at,
                        3
                    )
                )

            except Exception:

                logger.error(
                    "Unable to persist research failure."
                )

            raise
