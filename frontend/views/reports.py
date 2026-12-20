"""Browse eligible runs and preview authoritative reports."""

import streamlit as st

from frontend.components import api, blank, heading, read, timestamp
from frontend.viewer import result_view


heading("Reports", "Preview a saved investigation or export it for reading and sharing.", "Collections")
client = api()
state = st.session_state
if state.report_id:
    if st.button("Back to reports", icon=":material/arrow_back:"):
        state.report_id = None
        st.rerun()
    with st.spinner("Building report…"):
        report = client.report(state.report_id)
    result_view(report, preview=True)
    st.stop()

with st.container(key="report_status"):
    status = st.segmented_control(
        "Research status", ["completed", "partial"], default="completed", required=True,
        format_func=str.title, key="report_filter", persist_state="session"
    )
key = "offset_" + status
offset = state.setdefault(key, 0)
page = read(client.history, status=status, limit=10, offset=offset)
if not page["records"]:
    if offset:
        state[key] = 0
        st.rerun()
    blank(f"No {status} reports", "Completed and partial research can be exported from this page.")
else:
    st.caption(f'{page["total"]} {status} reports')
    for record in page["records"]:
        with st.container(border=True):
            st.text(record["query"])
            st.caption(f'{record["mode"].title()} · {timestamp(record["created_at"])}'
                       + (" · Cached" if record["cache_hit"] else ""))
            if st.button("Preview and export", key=record["id"], icon=":material/description:"):
                state.report_id = record["id"]
                st.rerun()
    with st.container(horizontal=True):
        if st.button("Previous", disabled=offset == 0):
            state[key] -= 10
            st.rerun()
        if st.button("Next", disabled=offset + 10 >= page["total"]):
            state[key] += 10
            st.rerun()
