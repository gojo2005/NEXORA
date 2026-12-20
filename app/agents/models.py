"""
This file defines shared communication models for NEXORA agents.
It standardizes research plans, delegated tasks, collected evidence,
and agent execution results using Pydantic schemas.
"""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

MAX_EVIDENCE_CONTENT = 6000


# Supported research worker agents
AgentType = Literal[
    "web",
    "academic",
    "document",
    "multimodal"
]


# ==========================================
# Research Task
# ==========================================

class ResearchTask(BaseModel):

    task_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    agent: AgentType

    query: str = Field(
        min_length=3,
        max_length=5000
    )

    objective: str


# ==========================================
# Research Plan
# ==========================================

class ResearchPlan(BaseModel):

    objective: str

    tasks: list[ResearchTask] = Field(
        default_factory=list,
        max_length=8
    )

    reasoning: str


# ==========================================
# Research Evidence
# ==========================================

class ResearchEvidence(BaseModel):

    evidence_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    source_type: Literal[
        "web",
        "wikipedia",
        "arxiv",
        "document",
        "image",
        "table",
        "ocr",
        "chart"
    ]

    title: str

    content: str

    url: str | None = None

    document_id: str | None = None

    filename: str | None = None

    page: int | None = None

    relevance_score: float | None = None

    metadata: dict = Field(
        default_factory=dict
    )


# ==========================================
# Agent Execution Result
# ==========================================

class AgentResult(BaseModel):

    task_id: str

    agent: AgentType

    query: str

    status: Literal[
        "completed",
        "partial",
        "failed"
    ]

    evidence: list[ResearchEvidence] = Field(
        default_factory=list
    )

    summary: str = ""

    warnings: list[str] = Field(default_factory=list)

    errors: list[str] = Field(
        default_factory=list
    )

    execution_time_seconds: float = 0.0
    
    # ==========================================
# Research Citation
# ==========================================

class ResearchCitation(BaseModel):

    citation_id: str

    evidence_id: str

    source_type: str

    title: str

    url: str | None = None

    document_id: str | None = None

    filename: str | None = None

    page: int | None = None

    metadata: dict = Field(
        default_factory=dict
    )


# ==========================================
# Final Synthesis Result
# ==========================================

class SynthesisResult(BaseModel):

    answer: str

    citations: list[ResearchCitation] = Field(
        default_factory=list
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    total_evidence: int = 0

    evidence_used: int = 0

    status: Literal[
        "completed",
        "partial",
        "failed"
    ]

    execution_time_seconds: float = 0.0
