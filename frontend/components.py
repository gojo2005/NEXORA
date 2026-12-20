"""Reusable studio navigation, status, data loading and task displays."""

from base64 import b64encode
from datetime import datetime
from html import escape
from pathlib import Path
from time import monotonic

import streamlit as st

from frontend.api_client import API
from frontend.sse_client import APIError


LOGO = Path(__file__).resolve().parents[1] / "shared" / "nexora.svg"
LOGO_URL = "data:image/svg+xml;base64," + b64encode(LOGO.read_bytes()).decode("ascii")
RUN_STATUSES = ("completed", "partial", "failed", "running", "pending")


def api() -> API:
    return st.session_state.research_api


def read(operation, *args, **kwargs):
    """Short, session-local cache for frequently repeated metadata reads."""
    cache = st.session_state.reads
    key = (operation.__name__, args, tuple(kwargs.items()))
    now = monotonic()
    if key not in cache or cache[key][0] < now:
        value = operation(*args, **kwargs)
        if len(cache) >= 40:
            cache.pop(next(iter(cache)))
        cache[key] = (now + 12, value)
    return cache[key][1]


def refresh(message=""):
    st.session_state.reads.clear()
    if message:
        st.session_state.notice = message
    st.rerun()


def dashboard(client: API):
    history = read(client.history, limit=6)
    counts = {name: read(client.history, status=name, limit=1)["total"] for name in RUN_STATUSES}
    return history, counts


def refresh_data() -> None:
    """Reload metadata only. The current page reloads its own filters on rerun."""
    state = st.session_state
    state.reads.clear()
    client = api()
    try:
        if read(client.health).get("status") != "healthy":
            raise APIError("The backend is unhealthy.")
        workspaces = read(client.workspaces)
        for workspace in workspaces:
            read(client.documents, workspace["id"])
        read(client.stats)
        dashboard(client)
    except APIError as error:
        state.refresh_error = str(error)
    else:
        state.last_refreshed = datetime.now().astimezone().strftime("%d %b %Y %H:%M:%S %z")
        state.notice = "Data refreshed."


def heading(title, subtitle, section="NEXORA"):
    st.html(f'<div class="nx-header"><img class="nx-mark" src="{LOGO_URL}" alt="">'
            f'<small>{escape(section)}</small>'
            f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>')


def blank(title, detail):
    st.html(f'<div class="nx-blank"><strong>{escape(title)}</strong>'
            f'<p>{escape(detail)}</p></div>')


def metrics(items):
    cards = "".join(
        f'<article><span>{escape(label)}</span><b>{escape(str(value))}</b></article>'
        for label, value in items
    )
    st.html(f'<div class="nx-kpis">{cards}</div>')


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%d %b %Y · %H:%M %Z")


def workspace_picker(key, optional=True):
    items = read(api().workspaces)
    names = {item["id"]: item["name"] for item in items}
    options = ([None] if optional else []) + list(names)
    if not options:
        return None
    selected = st.session_state.workspace
    chosen = st.selectbox(
        "Workspace", options, key=key, required=not optional, placeholder="No workspace",
        index=options.index(selected) if selected in options else 0,
        format_func=lambda uid: names.get(uid, "No workspace"),
        icon=":material/folder_open:"
    )
    st.session_state.workspace = chosen
    return next((item for item in items if item["id"] == chosen), None)


def confirm(label, message, key, disabled=False):
    with st.popover(label, icon=":material/delete:", disabled=disabled):
        st.text(message)
        return st.button("Confirm " + label.lower(), key=key, type="primary")


def status(value):
    st.html(f'<div class="nx-state"><i class="nx-{escape(value)}"></i>{escape(value.title())}</div>')


def sidebar(pages):
    with st.sidebar:
        st.html(f'<div class="nx-brand"><img width="44" height="44" src="{LOGO_URL}" alt="">'
                '<div><b>NEXORA</b><small>Research Intelligence Studio</small></div></div>')
        with st.container(key="nav", gap="xxsmall"):
            for i, page in enumerate(pages):
                if i in (0, 3, 5):
                    label = {0: "Workspace", 3: "Collections", 5: "System"}[i]
                    st.html(f'<span class="nx-label">{label}</span>')
                st.page_link(page, width="stretch")
        st.divider()
        try:
            online = read(api().health).get("status") == "healthy"
        except APIError:
            online = False
        status("online" if online else "offline")
        st.caption("Backend connected" if online else "Check your connection in Settings.")
        if st.session_state.run and st.session_state.run.active:
            st.info("Research in progress", icon=":material/hub:")
        st.caption("Anonymous history may expire or disappear on reload. Download reports you want to keep.")
        st.button("Refresh data", icon=":material/refresh:", type="tertiary",
                  key="refresh_data", on_click=refresh_data)
        if "refresh_error" in st.session_state:
            st.warning("Refresh incomplete. " + st.session_state.pop("refresh_error"))
        if "last_refreshed" in st.session_state:
            st.caption("Last refreshed " + st.session_state.last_refreshed)


def task_cards(tasks):
    for task in tasks:
        state = task.get("status", "planned")
        details = [task["task_id"][:8]]
        if "evidence_count" in task:
            details.append(f'{task["evidence_count"]} evidence items')
        if "execution_time_seconds" in task:
            details.append(f'{task["execution_time_seconds"]:.2f} s')
        objective = task.get("objective") or task.get("query", "")
        st.html(
            f'<article class="nx-task"><header><b>{escape(task["agent"].title())}</b>'
            f'<span class="nx-{escape(state)}">{escape(state.title())}</span></header>'
            f'<p>{escape(objective)}</p><small>{escape(" · ".join(details))}</small></article>'
        )
        for warning in task.get("warnings", []):
            st.text("Provider warning · " + warning)
        for error in task.get("errors", []):
            st.text(error)


def workflow(plan=None, tasks=None, cached=False):
    if cached:
        st.info("Cache hit. No agents ran for this request.")
        if plan:
            st.caption("Original research objective")
            st.text(plan["objective"])
        return
    if plan:
        st.text(plan["objective"])
    workers = "Research agents"
    if plan:
        workers = " + ".join(dict.fromkeys(t["agent"].title() for t in plan["tasks"])) or "No tasks"
    st.html(
        '<div class="nx-workflow"><div><b>Supervisor</b><small>Research plan</small></div>'
        f'<div><b>{escape(workers)}</b><small>Parallel evidence collection</small></div>'
        '<div><b>Synthesizer</b><small>Findings and references</small></div></div>'
    )
    if tasks:
        planned = {t["task_id"]: t for t in (plan or {}).get("tasks", [])}
        task_cards([{**planned.get(t["task_id"], {}), **t} for t in tasks])
    elif plan:
        task_cards(plan["tasks"])
