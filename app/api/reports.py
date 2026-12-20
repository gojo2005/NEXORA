"""Serve on-demand research reports and in-memory downloads."""

import re
from collections.abc import Callable
from typing import TypeVar

from fastapi import APIRouter, HTTPException, Response

from app.reports.models import ResearchReport
from app.services.report import ReportService, ReportUnavailable
from app.utils.logger import get_logger


logger = get_logger(__name__)
service = ReportService()
Result = TypeVar("Result")

router = APIRouter(
    prefix="/reports",
    tags=["Reports"],
    responses={
        404: {"description": "Research record not found"},
        409: {"description": "Research pending, running or failed"},
        500: {"description": "Report data unavailable or export failed"}
    }
)


def _generate(operation: Callable[[str], Result], research_id: str) -> Result:
    try:
        return operation(research_id)
    except ReportUnavailable as error:
        raise HTTPException(409, detail=str(error)) from error
    except LookupError as error:
        raise HTTPException(404, detail="Research record not found.") from error
    except Exception as error:
        logger.error("Report generation failed: %s", type(error).__name__)
        raise HTTPException(500, detail="Unable to generate research report.") from error


def _attachment(research_id: str, extension: str) -> dict[str, str]:
    identifier = re.sub(r"[^A-Za-z0-9_-]+", "-", research_id).strip("-_")[:80]
    filename = f"nexora-research-{identifier or 'report'}.{extension}"
    return {"Content-Disposition": f'attachment; filename="{filename}"'}


@router.get("/{research_id}", response_model=ResearchReport)
def get_report(research_id: str) -> ResearchReport:
    """Build a structured report from completed or partial research."""
    return _generate(service.get_report, research_id)


@router.get(
    "/{research_id}/markdown",
    response_class=Response,
    responses={200: {"content": {"text/markdown": {"schema": {"type": "string"}}}}}
)
def download_markdown(research_id: str) -> Response:
    """Download the findings, citations and execution details as UTF-8 Markdown."""
    return Response(
        _generate(service.export_markdown, research_id),
        media_type="text/markdown",
        headers=_attachment(research_id, "md")
    )


@router.get(
    "/{research_id}/pdf",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {
        "schema": {"type": "string", "format": "binary"}
    }}}}
)
def download_pdf(research_id: str) -> Response:
    """Download a paginated A4 PDF generated in memory."""
    return Response(
        _generate(service.export_pdf, research_id),
        media_type="application/pdf",
        headers=_attachment(research_id, "pdf")
    )
