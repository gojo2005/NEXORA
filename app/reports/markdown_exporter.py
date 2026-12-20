"""Export structured research reports as Markdown."""

from app.reports.builder import report_sections
from app.reports.models import ResearchReport
from shared.markdown_math import math_markdown


def export_markdown(report: ResearchReport) -> str:
    """Keep the original answer and inline citation markers intact."""

    blocks = [f"# {report.title}"]
    for section in report_sections(report):
        blocks.append(f"## {section.heading}")
        if section.heading in {"Research question", "Research findings"}:
            blocks.extend(math_markdown(entry) for entry in section.entries)
        else:
            blocks.append("\n".join(
                "- " + entry.replace("\n", "\n  ") for entry in section.entries
            ))

    return "\n\n".join(blocks) + "\n"
