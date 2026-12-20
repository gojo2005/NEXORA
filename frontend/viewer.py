"""Read persisted results and render references and on-demand exports."""

from functools import partial
from html import escape
import re
from urllib.parse import urlsplit

import streamlit as st

from frontend.components import api, blank, metrics, status, task_cards, timestamp, workflow
from frontend.config import web_url
from shared.markdown_math import math_markdown


def citation_data(item):
    url = item.get("url") or ""
    details = [item["source_type"].title()]
    if item.get("filename"):
        details.append(item["filename"])
    if item.get("page") is not None:
        details.append(f'Page {item["page"]}')
    if item.get("document_id") and not item.get("filename"):
        details.append("Document " + item["document_id"])
    return item["citation_id"], item["title"], " · ".join(details), url if web_url(url) else None


def citations(items):
    if not items:
        blank("No references recorded", "This response has no mapped source identifiers.")
    for item in items:
        identifier, title, details, link = citation_data(item)
        anchor = ""
        if link:
            domain = urlsplit(link).hostname
            anchor = (f'<a href="{escape(link)}" target="_blank" rel="noopener noreferrer">'
                      f'{escape(domain)} ↗</a>')
        st.html(
            f'<article class="nx-source"><b>[{escape(identifier)}]</b>'
            f'<strong>{escape(title)}</strong><small>{escape(details)}</small>{anchor}</article>'
        )


def public_text(answer: str) -> str:
    """Hide tagged reasoning even when its closing tag hasn't streamed yet."""
    return re.sub(r"(?is)<(think|thinking|reasoning)>.*?(?:</\1>|\Z)", "", answer)


def findings(answer: str, *, streaming: bool = False):
    # Preserve Markdown formatting. Block remote images and embedded markup.
    public = public_text(answer)
    st.markdown(math_markdown(public, frontend=True, streaming=streaming))


def exports(uid, preview=False):
    with st.container(horizontal=True):
        if not preview and st.button("View report", icon=":material/description:", key="view_" + uid):
            st.session_state.report_id = uid
            st.switch_page("views/reports.py")
        for kind, label, suffix, mime in [
            ("markdown", "Markdown", "md", "text/markdown"),
            ("pdf", "PDF", "pdf", "application/pdf")
        ]:
            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "-", uid)[:80]
            # Streamlit invokes the bound HTTP call only when the user downloads.
            st.download_button(
                label, partial(api().download, uid, kind), f"nexora-research-{safe_id}.{suffix}", mime,
                key=f"download_{kind}_{uid}", on_click="ignore", icon=":material/file_download:"
            )


def result_view(result, preview=False, request_seconds: float | None = None):
    uid = result["research_id"]
    if preview:
        st.subheader(result["title"])
        st.caption("Generated " + timestamp(result["generated_at"]))
    st.text(result["query"])
    with st.container(horizontal=True, vertical_alignment="center"):
        status(result["status"])
        st.caption(result["mode"].title() + " research")
        if result["cache_hit"]:
            st.badge("Cache hit", color="green", icon=":material/bolt:")
        else:
            st.caption("New execution")
        if request_seconds is not None:
            st.caption(f"Request time {request_seconds:.3f} s")
        else:
            st.caption(f'Backend time {result["metrics"]["execution_time_seconds"]:.3f} s')
    if result["status"] in {"completed", "partial"}:
        exports(uid, preview)
    with st.container(key="reading"):
        answer, refs, method, details = st.tabs([
            "Findings", f'Sources ({len(result["citations"])})', "Methodology", "Run details"
        ])
    with answer:
        findings(result["answer"])
        if result["limitations"]:
            st.markdown("#### Research limitations")
            for limitation in result["limitations"]:
                st.text(limitation)
        with st.expander("Copy findings", icon=":material/content_copy:"):
            st.code(public_text(result["answer"]), language=None, wrap_lines=True)
    with refs:
        citations(result["citations"])
    with method:
        if result["plan"]:
            workflow(result["plan"], cached=result["cache_hit"])
        else:
            st.caption("No supervisor plan recorded.")
        st.markdown("#### Agent executions")
        if not result["agent_executions"]:
            st.caption("No agent executions for this request.")
        task_cards(result["agent_executions"])
        for warning in result.get("provider_warnings", []):
            st.text("Provider warning · " + warning)
    with details:
        m = result["metrics"]
        metrics([("Evidence collected", m["total_evidence"]), ("Evidence used", m["evidence_used"]),
                 ("Citations", m["total_citations"]), ("Backend time", f'{m["execution_time_seconds"]:.3f} s')])
        st.text(f'Research ID  {uid}')
        if result["workspace_id"]:
            st.text("Workspace  " + result["workspace_id"])
        if result["cached_from_research_id"]:
            st.text("Cached from  " + result["cached_from_research_id"])
        st.text(f'Tasks  {m["total_tasks"]} total · {m["completed_tasks"]} completed · '
                f'{m["partial_tasks"]} partial · {m["failed_tasks"]} failed')
