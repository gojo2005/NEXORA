"""Browse saved research with server filters and page-local search."""

import streamlit as st

from frontend.components import api, blank, confirm, heading, read, refresh, status, timestamp
from frontend.sse_client import APIError
from frontend.viewer import result_view


heading("Research Library", "Revisit findings, review agent activity and manage saved runs.", "Collections")
state = st.session_state
client = api()

if state.selected:
    uid = state.selected
    if st.button("Back to all runs", icon=":material/arrow_back:"):
        state.selected = None
        refresh()
    try:
        record = client.record(uid)
        if record["status"] in ("pending", "running", "failed"):
            st.text(record["query"])
            status(record["status"])
            st.text("Research ID  " + uid)
            st.caption("Check again for updates or return to the library.")
            if st.button("Check again"):
                refresh()
        else:
            result_view(client.response(uid))
    except APIError as error:
        st.error(str(error))
    st.stop()

names = {w["id"]: w["name"] for w in read(client.workspaces)}
with st.container(border=True):
    text = st.text_input("Search loaded records", icon=":material/search:",
                         placeholder="Filter questions on this page", key="library_query", persist_state="session")
    a, b, c = st.columns(3)
    workspace = a.selectbox("Workspace", [None, *names], format_func=lambda x: names.get(x, "All workspaces"),
                            key="library_space", persist_state="session")
    mode = b.selectbox("Mode", [None, "quick", "deep"], format_func=lambda x: (x or "All modes").title(),
                       key="library_mode", persist_state="session")
    phase = c.selectbox("Status", [None, "completed", "partial", "running", "pending", "failed"],
                        format_func=lambda x: (x or "All statuses").title(), key="library_status", persist_state="session")
filters = (workspace, mode, phase)
if state.get("library_filters") != filters:
    state.library_filters = filters
    state.library_offset = 0
offset = state.library_offset
page = read(client.history, workspace_id=workspace, mode=mode, status=phase, limit=10, offset=offset)
if offset and not page["records"]:
    state.library_offset = 0
    st.rerun()
matches = [item for item in page["records"] if text.strip().casefold() in item["query"].casefold()]
st.caption(f'{page["total"]} runs across pages · {len(matches)} shown on this page')
if not matches:
    blank("No matching research", "Adjust the filters or start a new question in Research Studio.")
for item in matches:
    uid = item["id"]
    with st.container(border=True):
        st.text(item["query"])
        with st.container(horizontal=True, vertical_alignment="center"):
            status(item["status"])
            st.caption(f'{item["mode"].title()} · {timestamp(item["created_at"])} · '
                       f'{item["execution_time_seconds"]:.2f} s')
            if item["cache_hit"]:
                st.badge("Cached")
        if item["workspace_id"]:
            st.text(names.get(item["workspace_id"], "Former workspace"))
        with st.container(horizontal=True):
            if st.button("Open", key="open_" + uid, icon=":material/arrow_forward:"):
                state.selected = uid
                st.rerun()
            if item["status"] in {"completed", "partial"}:
                if st.button("Report", key="report_" + uid, icon=":material/description:"):
                    state.report_id = uid
                    st.switch_page("views/reports.py")
            if confirm("Delete run", "Permanently delete this run and its report?",
                       "delete_" + uid, disabled=item["status"] in {"running", "pending"}):
                client.delete_record(uid)
                if state.report_id == uid:
                    state.report_id = None
                if state.run and state.run.research_id == uid:
                    state.run = None
                refresh("Run deleted.")
with st.container(horizontal=True, vertical_alignment="center"):
    if st.button("Previous", disabled=offset == 0):
        state.library_offset -= 10
        st.rerun()
    st.caption(f'Page {offset // 10 + 1} of {max(1, (page["total"] + 9) // 10)}')
    if st.button("Next", disabled=offset + 10 >= page["total"]):
        state.library_offset += 10
        st.rerun()
