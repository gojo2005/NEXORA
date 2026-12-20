"""
This file exposes research execution, real-time SSE streaming,
persistent research history and cache management endpoints.
It converts LangGraph execution state into structured API responses.
"""

import asyncio

from typing import Literal

from fastapi import (
    APIRouter,
    HTTPException,
    Query
)

from pydantic import ValidationError
from app.quotas import enforce_research

from app.schemas import (
    ResearchRequest,
    ResearchResponse,
    CitationResponse,
    ResearchTaskResponse,
    ResearchPlanResponse,
    AgentExecutionResponse,
    ResearchMetrics,
    ResearchHistoryItem,
    ResearchHistoryResponse,
    CacheStatisticsResponse
)

from app.graph.state import ResearchState
from app.storage.redis_cache import refresh

from app.services.persistent_research import (
    PersistentResearchService
)

from app.services.streaming_research import (
    StreamingResearchService
)

from app.services.cache import (
    ResearchCacheService,
    WorkspaceNotFound,
    generate_cache_key
)

from app.streaming.transport import ResearchStreamingResponse, stream_sse

from app.storage.research import ResearchRepository

from app.utils.logger import get_logger


logger = get_logger(__name__)


router = APIRouter(
    prefix="/research",
    tags=["Research"]
)


research_service = PersistentResearchService()

streaming_service = StreamingResearchService()

research_repository = ResearchRepository()

cache_service = ResearchCacheService()


# ==========================================
# Convert Graph State to API Response
# ==========================================

def build_research_response(
    state: ResearchState
) -> ResearchResponse:

    synthesis = state.get("synthesis")

    plan = state.get("plan")

    agent_results = state.get("agent_results", [])

    plan_response = None

    if plan:

        task_order = {
            task.task_id: index
            for index, task in enumerate(plan.tasks)
        }

        agent_results = sorted(
            agent_results,
            key=lambda result: task_order.get(
                result.task_id,
                len(task_order)
            )
        )

        plan_response = ResearchPlanResponse(
            objective=plan.objective,
            reasoning=plan.reasoning,
            tasks=[
                ResearchTaskResponse(
                    task_id=task.task_id,
                    agent=task.agent,
                    query=task.query,
                    objective=task.objective
                )
                for task in plan.tasks
            ]
        )

    agent_executions = [

        AgentExecutionResponse(
            task_id=result.task_id,
            agent=result.agent,
            query=result.query,
            status=result.status,
            evidence_count=len(result.evidence),
            execution_time_seconds=(
                result.execution_time_seconds
            ),
            errors=result.errors
        )

        for result in agent_results
    ]

    citations = []

    sources = []

    limitations = list(
        state.get("errors", [])
    )

    if synthesis:

        limitations.extend(
            synthesis.limitations
        )

        for citation in synthesis.citations:

            citations.append(
                CitationResponse(
                    citation_id=citation.citation_id,
                    evidence_id=citation.evidence_id,
                    source_type=citation.source_type,
                    title=citation.title,
                    url=citation.url,
                    document_id=citation.document_id,
                    filename=citation.filename,
                    page=citation.page
                )
            )

            if citation.url:

                source = citation.url

            elif citation.filename:

                source = citation.filename

                if citation.page is not None:

                    source += f" — Page {citation.page}"

            else:

                source = citation.title

            sources.append(source)

    sources = list(
        dict.fromkeys(sources)
    )

    limitations = list(
        dict.fromkeys(limitations)
    )

    agents_used = list(
        dict.fromkeys(
            result.agent
            for result in agent_results
        )
    )

    metrics = ResearchMetrics(

        total_tasks=(
            len(plan.tasks)
            if plan
            else len(agent_results)
        ),

        completed_tasks=sum(
            result.status == "completed"
            for result in agent_results
        ),

        partial_tasks=sum(
            result.status == "partial"
            for result in agent_results
        ),

        failed_tasks=sum(
            result.status == "failed"
            for result in agent_results
        ),

        total_evidence=(
            synthesis.total_evidence
            if synthesis
            else sum(
                len(result.evidence)
                for result in agent_results
            )
        ),

        evidence_used=(
            synthesis.evidence_used
            if synthesis
            else 0
        ),

        total_citations=len(citations),

        execution_time_seconds=state.get(
            "execution_time_seconds",
            0.0
        )
    )

    return ResearchResponse(

        research_id=state["research_id"],

        query=state["query"],

        mode=state.get("mode", "quick"),

        workspace_id=state.get("workspace_id"),

        answer=(
            synthesis.answer
            if synthesis
            else "Research could not be completed."
        ),

        status=(
            synthesis.status
            if synthesis
            else "failed"
        ),

        sources=sources,

        citations=citations,

        agents_used=agents_used,

        plan=plan_response,

        agent_executions=agent_executions,
        provider_warnings=list(dict.fromkeys(
            warning for result in agent_results for warning in result.warnings
        )),

        limitations=limitations,

        metrics=metrics
    )


# ==========================================
# Execute Persistent Research
# ==========================================

@router.post(
    "",
    response_model=ResearchResponse,
    summary="Execute persistent multi-agent research"
)
async def research(
    request: ResearchRequest
):

    await asyncio.to_thread(enforce_research, request.mode)
    try:

        refresh.set(request.force_refresh)
        response = await research_service.execute(
            request=request,
            response_builder=build_research_response
        )

        return response

    except WorkspaceNotFound as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.error(
            "Research endpoint failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Research execution failed."
        ) from error


# ==========================================
# Streaming Research Endpoint
# ==========================================

@router.post(
    "/stream",
    response_class=ResearchStreamingResponse,
    summary="Stream multi-agent research execution",
    responses={
        200: {
            "description": "Real-time research event stream",
            "content": {
                "text/event-stream": {}
            }
        }
    }
)
async def stream_research(
    request: ResearchRequest
):
    """Execute research and stream progress using SSE."""

    await asyncio.to_thread(enforce_research, request.mode)
    # Validate workspace before opening the stream.

    try:

        await asyncio.to_thread(
            generate_cache_key,
            query=request.query,
            mode=request.mode,
            workspace_id=request.workspace_id
        )

    except WorkspaceNotFound as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.error(
            "Streaming initialization failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to initialize streaming research."
        ) from error

    # Initialize the asynchronous research event generator.

    refresh.set(request.force_refresh)
    events = streaming_service.stream(
        request=request,
        response_builder=build_research_response
    )

    # Deliver SSE events and periodic heartbeats.

    return ResearchStreamingResponse(

        stream_sse(events),

        media_type="text/event-stream",

        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# ==========================================
# Retrieve Research History
# ==========================================

@router.get(
    "/history",
    response_model=ResearchHistoryResponse,
    summary="Retrieve paginated research history"
)
def get_research_history(

    workspace_id: str | None = None,

    status: Literal[
        "pending",
        "running",
        "completed",
        "partial",
        "failed"
    ] | None = None,

    mode: Literal["quick", "deep"] | None = None,

    limit: int = Query(
        default=20,
        ge=1,
        le=100
    ),

    offset: int = Query(
        default=0,
        ge=0
    )
):

    records = research_repository.list_runs(
        workspace_id=workspace_id,
        status=status,
        mode=mode,
        limit=limit,
        offset=offset
    )

    total = research_repository.count_runs(
        workspace_id=workspace_id,
        status=status,
        mode=mode
    )

    return ResearchHistoryResponse(
        total=total,
        limit=limit,
        offset=offset,
        records=[
            ResearchHistoryItem.model_validate(record)
            for record in records
        ]
    )


# ==========================================
# Cache Statistics
# ==========================================

@router.get(
    "/cache/stats",
    response_model=CacheStatisticsResponse,
    summary="Retrieve research cache statistics"
)
def get_cache_statistics():

    return CacheStatisticsResponse.model_validate(
        cache_service.get_statistics()
    )


# ==========================================
# Clean Expired Cache Entries
# ==========================================

@router.post(
    "/cache/cleanup",
    summary="Remove expired research cache entries"
)
def cleanup_cache():

    deleted = cache_service.cleanup_expired()

    return {
        "message": "Expired cache entries removed.",
        "deleted_entries": deleted
    }


# ==========================================
# Clear Entire Research Cache
# ==========================================

@router.delete(
    "/cache",
    summary="Clear all cached research responses"
)
def clear_cache():

    deleted = cache_service.clear_cache()

    return {
        "message": "Research cache cleared.",
        "deleted_entries": deleted
    }


# ==========================================
# Invalidate Workspace Cache
# ==========================================

@router.delete(
    "/cache/workspace/{workspace_id}",
    summary="Invalidate workspace research cache"
)
def invalidate_workspace_cache(
    workspace_id: str
):

    deleted = cache_service.invalidate_workspace(
        workspace_id
    )

    return {
        "workspace_id": workspace_id,
        "deleted_entries": deleted
    }


# ==========================================
# Retrieve Individual Research Record
# ==========================================

@router.get(
    "/history/{research_id}",
    response_model=ResearchHistoryItem,
    summary="Retrieve research execution metadata"
)
def get_research_record(
    research_id: str
):

    record = research_repository.get_by_id(
        research_id
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail="Research record not found."
        )

    return ResearchHistoryItem.model_validate(
        record
    )


# ==========================================
# Retrieve Complete Research Report
# ==========================================

@router.get(
    "/history/{research_id}/response",
    response_model=ResearchResponse,
    summary="Retrieve a stored research response"
)
def get_stored_response(
    research_id: str
):

    record = research_repository.get_by_id(
        research_id
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail="Research record not found."
        )

    if not record["response_json"]:

        raise HTTPException(
            status_code=409,
            detail="No stored response is available."
        )

    try:
        return ResearchResponse.model_validate_json(record["response_json"])
    except ValidationError as error:
        raise HTTPException(
            status_code=500,
            detail="Stored research response is invalid."
        ) from error


# ==========================================
# Delete Research History
# ==========================================

@router.delete(
    "/history/{research_id}",
    summary="Delete a completed research record"
)
def delete_research_record(
    research_id: str
):

    record = research_repository.get_by_id(
        research_id
    )

    if record is None:

        raise HTTPException(
            status_code=404,
            detail="Research record not found."
        )

    if record["status"] in {"pending", "running"}:

        raise HTTPException(
            status_code=409,
            detail="Cannot delete an active research execution."
        )

    deleted = research_repository.delete(
        research_id
    )

    if not deleted:

        raise HTTPException(
            status_code=409,
            detail="Research record could not be deleted."
        )

    return {
        "message": "Research record deleted.",
        "research_id": research_id
    }
