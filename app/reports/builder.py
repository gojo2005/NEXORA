"""Build reports and organize their contents for both export formats."""

from collections.abc import Iterator
from datetime import datetime, timezone
from typing import NamedTuple

from app.reports.models import ResearchReport
from app.schemas import ResearchResponse


def build_report(response: ResearchResponse) -> ResearchReport:
    """Snapshot a finished response without generating new findings."""

    if response.status == "failed":
        raise ValueError("Failed research cannot be exported.")

    return ResearchReport(
        **response.model_dump(),
        generated_at=datetime.now(timezone.utc)
    )


class Section(NamedTuple):
    heading: str
    entries: list[str]


def report_sections(report: ResearchReport) -> Iterator[Section]:
    """Use the same labels and recorded facts in both formats."""

    yield Section("Research question", [report.query])

    metadata = [
        f"Research ID: {report.research_id}",
        f"Mode: {report.mode}",
        f"Status: {report.status}",
        f"Generated: {report.generated_at.isoformat()}",
        "Result: Cached" if report.cache_hit else "Result: Newly executed"
    ]
    if report.workspace_id:
        metadata.append(f"Workspace: {report.workspace_id}")
    if report.cache_hit and report.cached_from_research_id:
        metadata.append(f"Original research ID: {report.cached_from_research_id}")
    yield Section("Research metadata", metadata)
    yield Section("Research findings", [report.answer])

    plan = report.plan
    methodology = []
    if plan:
        if report.cache_hit:
            methodology.append("Plan from the original research.")
        methodology.extend([
            f"Objective: {plan.objective}",
            f"Rationale: {plan.reasoning}"
        ])
        for task in plan.tasks:
            methodology.append(
                f"{task.agent} ({task.task_id}): {task.objective} — {task.query}"
            )
    yield Section("Research methodology", methodology or ["No plan recorded."])

    executions = []
    if report.cache_hit:
        executions.append("Cached response. No agents ran for this request.")
    else:
        for run in report.agent_executions:
            executions.append(
                f"{run.agent} ({run.task_id}) — {run.status}, "
                f"{run.evidence_count} evidence items, "
                f"{run.execution_time_seconds} s — {run.query}"
            )
            executions.extend(f"{run.agent} error: {error}" for error in run.errors)
        if not executions and report.agents_used:
            executions.append("Agents: " + ", ".join(report.agents_used))
    executions.extend(f"Provider warning: {warning}" for warning in report.provider_warnings)
    yield Section("Agent execution summary", executions or ["No executions recorded."])

    references = []
    for citation in report.citations:
        fields = [f"[{citation.citation_id}] {citation.title}", citation.source_type]
        if citation.filename:
            fields.append(citation.filename)
        elif citation.document_id:
            fields.append(citation.document_id)
        if citation.page is not None:
            fields.append(f"Page {citation.page}")
        if citation.url:
            fields.append(citation.url)
        references.append(" — ".join(fields))
    yield Section(
        "Sources and references",
        references or report.sources or ["No sources recorded."]
    )
    yield Section("Research limitations", report.limitations or ["None recorded."])

    metrics = report.metrics
    yield Section("Execution metrics", [
        f"Total tasks: {metrics.total_tasks}",
        f"Completed tasks: {metrics.completed_tasks}",
        f"Partial tasks: {metrics.partial_tasks}",
        f"Failed tasks: {metrics.failed_tasks}",
        f"Total evidence: {metrics.total_evidence}",
        f"Evidence used: {metrics.evidence_used}",
        f"Total citations: {metrics.total_citations}",
        f"Execution time: {metrics.execution_time_seconds} s"
    ])
