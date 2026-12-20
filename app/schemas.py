#A schema defines the expected structure, data types and validation rules of data entering or leaving an application.

"""
This file defines the Pydantic API schemas used by NEXORA.
It validates incoming requests and structures outgoing responses
for research, workspaces, documents, retrieval, history and caching.
"""

from typing import Literal, Any

from pydantic import (
    BaseModel,
    Field,
    field_validator
)


# ==========================================
# Health Schemas
# ==========================================

class HealthResponse(BaseModel):

    status: str
    environment: str
    max_upload_size_mb: int
    max_pdf_pages: int


# ==========================================
# Research Request
# ==========================================

class ResearchRequest(BaseModel):

    query: str = Field(
        ...,
        min_length=3,
        max_length=5000,
        description="Research question"
    )

    mode: Literal["quick", "deep"] = Field(
        default="quick",
        description="Research execution mode"
    )

    workspace_id: str | None = Field(
        default=None,
        description="Optional document workspace ID"
    )

    # Phase 8: Bypass cached research results
    force_refresh: bool = Field(
        default=False,
        description="Bypass cached research results."
    )

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value):

        if isinstance(value, str):
            return value.strip()

        return value


# ==========================================
# Research Citation
# ==========================================

class CitationResponse(BaseModel):

    citation_id: str

    evidence_id: str

    source_type: str

    title: str

    url: str | None = None

    document_id: str | None = None

    filename: str | None = None

    page: int | None = None


# ==========================================
# Research Task
# ==========================================

class ResearchTaskResponse(BaseModel):

    task_id: str

    agent: str

    query: str

    objective: str


# ==========================================
# Research Plan
# ==========================================

class ResearchPlanResponse(BaseModel):

    objective: str

    reasoning: str

    tasks: list[ResearchTaskResponse] = Field(
        default_factory=list
    )


# ==========================================
# Agent Execution Summary
# ==========================================

class AgentExecutionResponse(BaseModel):

    task_id: str

    agent: str

    query: str

    status: Literal[
        "completed",
        "partial",
        "failed"
    ]

    evidence_count: int = 0

    execution_time_seconds: float = 0.0

    errors: list[str] = Field(
        default_factory=list
    )


# ==========================================
# Research Metrics
# ==========================================

class ResearchMetrics(BaseModel):

    total_tasks: int = 0

    completed_tasks: int = 0

    partial_tasks: int = 0

    failed_tasks: int = 0

    total_evidence: int = 0

    evidence_used: int = 0

    total_citations: int = 0

    execution_time_seconds: float = 0.0


# ==========================================
# Research Response
# ==========================================

CONTEXT_LIMIT = "Some collected evidence was excluded because of context budget limits."


class ResearchResponse(BaseModel):

    research_id: str

    query: str

    mode: Literal["quick", "deep"]

    workspace_id: str | None = None

    answer: str

    status: Literal[
        "completed",
        "partial",
        "failed"
    ]

    sources: list[str] = Field(
        default_factory=list
    )

    citations: list[CitationResponse] = Field(
        default_factory=list
    )

    agents_used: list[str] = Field(
        default_factory=list
    )

    plan: ResearchPlanResponse | None = None

    agent_executions: list[
        AgentExecutionResponse
    ] = Field(
        default_factory=list
    )

    provider_warnings: list[str] = Field(default_factory=list)

    limitations: list[str] = Field(
        default_factory=list
    )

    metrics: ResearchMetrics = Field(
        default_factory=ResearchMetrics
    )

    # Phase 8: Cache metadata

    cache_hit: bool = False

    cached_from_research_id: str | None = None

    def is_cacheable(self) -> bool:
        """Only a normal context cutoff can qualify a partial run for reuse."""
        if self.cache_hit or not self.answer.strip():
            return False
        metrics = self.metrics
        if (
            metrics.failed_tasks or metrics.partial_tasks
            or metrics.total_tasks != metrics.completed_tasks
            or len(self.agent_executions) != metrics.completed_tasks
            or any(run.status != "completed" or run.errors for run in self.agent_executions)
            or not self.citations or metrics.total_citations != len(self.citations)
        ):
            return False
        if self.status == "completed":
            return not self.limitations
        return (
            self.status == "partial"
            and self.limitations == [CONTEXT_LIMIT]
            and metrics.completed_tasks > 0
            and 0 < metrics.evidence_used < metrics.total_evidence
        )


# ==========================================
# Workspace Schemas
# ==========================================

class WorkspaceCreate(BaseModel):

    name: str = Field(
        ...,
        min_length=1,
        max_length=100
    )

    description: str | None = None


class WorkspaceUpdate(BaseModel):

    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100
    )

    description: str | None = None


class WorkspaceResponse(BaseModel):

    id: str

    name: str

    description: str | None = None

    created_at: str

    updated_at: str


# ==========================================
# Document Schemas
# ==========================================

class DocumentResponse(BaseModel):

    id: str

    workspace_id: str

    filename: str

    status: Literal[
        "processing",
        "completed",
        "partial",
        "failed"
    ]

    ingestion_result: dict[str, Any] = Field(
        default_factory=dict
    )

    created_at: str

    updated_at: str


class DocumentUploadResponse(BaseModel):

    document: DocumentResponse

    duplicate: bool = False

    message: str


# ==========================================
# Retrieval Schemas
# ==========================================

class RetrievalRequest(BaseModel):

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value):
        return value.strip() if isinstance(value, str) else value

    query: str = Field(
        ...,
        min_length=3,
        max_length=5000
    )

    workspace_id: str

    top_k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    use_reranking: bool = True

    expand_parents: bool = True


class RetrievalResult(BaseModel):

    chunk_id: str

    document_id: str

    filename: str

    page: int

    modality: str

    text: str

    dense_score: float | None = None

    sparse_score: float | None = None

    rrf_score: float | None = None

    rerank_score: float | None = None
    rerank_warning: str | None = None


class RetrievalResponse(BaseModel):

    query: str

    total_results: int

    results: list[RetrievalResult] = Field(
        default_factory=list
    )


# ==========================================
# Phase 8: Research History Schemas
# ==========================================

class ResearchHistoryItem(BaseModel):

    id: str

    workspace_id: str | None = None

    query: str

    mode: Literal["quick", "deep"]

    status: Literal[
        "pending",
        "running",
        "completed",
        "partial",
        "failed"
    ]

    error_message: str | None = None

    execution_time_seconds: float = 0.0

    cache_hit: bool = False

    cached_from_research_id: str | None = None

    created_at: str

    updated_at: str

    completed_at: str | None = None


class ResearchHistoryResponse(BaseModel):

    total: int

    limit: int

    offset: int

    records: list[ResearchHistoryItem] = Field(
        default_factory=list
    )


# ==========================================
# Phase 8: Cache Statistics Schema
# ==========================================

class CacheStatisticsResponse(BaseModel):

    total_hits: int = 0

    total_misses: int = 0

    total_requests: int = 0

    total_writes: int = 0

    total_invalidations: int = 0

    total_entries: int = 0

    active_entries: int = 0

    expired_entries: int = 0

    hit_rate: float = 0.0
