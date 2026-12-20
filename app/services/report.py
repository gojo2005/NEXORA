"""Generate reports on demand from SQLite research history."""

from app.reports.builder import build_report
from app.reports.markdown_exporter import export_markdown
from app.reports.models import ResearchReport
from app.reports.pdf_exporter import export_pdf
from app.schemas import ResearchResponse
from app.storage.research import ResearchRepository
from app.utils.logger import get_logger


logger = get_logger(__name__)


class ReportUnavailable(ValueError):
    """The research run has no exportable terminal state."""


class ReportService:
    """Read one consistent research record per export."""

    def __init__(self, repository: ResearchRepository | None = None):
        self.repository = repository if repository is not None else ResearchRepository()

    def get_report(self, research_id: str) -> ResearchReport:
        record = self.repository.get_by_id(research_id)
        if record is None:
            raise LookupError("Research record not found.")

        status = record["status"]
        if status in {"pending", "running"}:
            raise ReportUnavailable(f"Research is still {status}.")
        if status not in {"completed", "partial"}:
            raise ReportUnavailable("Research did not complete successfully.")
        if not record.get("response_json"):
            raise ValueError("Research response is unavailable.")

        response = ResearchResponse.model_validate_json(record["response_json"])
        if response.research_id != research_id or response.status != status:
            raise ValueError("Stored response does not match the research record.")

        logger.info("Building research report: %s", research_id)
        return build_report(response)

    def export_markdown(self, research_id: str) -> str:
        return export_markdown(self.get_report(research_id))

    def export_pdf(self, research_id: str) -> bytes:
        return export_pdf(self.get_report(research_id))
