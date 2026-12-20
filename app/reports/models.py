"""Structured reports based on the stored research response."""

from datetime import datetime
from typing import Literal

from app.schemas import ResearchResponse


class ResearchReport(ResearchResponse):
    """The original findings and execution details with report metadata."""

    title: str = "NEXORA Research Report"
    generated_at: datetime
    status: Literal["completed", "partial"]
