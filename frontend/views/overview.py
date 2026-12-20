"""Global statistics and recent research activity."""

import streamlit as st

from frontend.components import api, blank, dashboard, heading, metrics, read, status, timestamp


heading("Research overview", "Explore. Discover. Understand.", "Intelligence dashboard")
with st.container(horizontal=True):
    if st.button("New research", type="primary", icon=":material/add:"):
        st.switch_page("views/studio.py")
    if st.button("Upload documents", icon=":material/upload_file:"):
        st.switch_page("views/knowledge.py")
    if st.button("View reports", icon=":material/description:"):
        st.switch_page("views/reports.py")

client = api()
history, counts = dashboard(client)
stats = read(client.stats)
total = history["total"]
metrics([
    ("Research runs", total), ("Completed", counts["completed"]), ("Partial", counts["partial"]),
    ("Workspaces", len(read(client.workspaces))),
    ("Cache hit rate", f'{stats["hit_rate"]:.1f}%' if stats["total_requests"] else "—")
])
activity, distribution = st.columns([1.8, 1], gap="medium")
with activity:
    st.subheader("Recent activity")
    if not history["records"]:
        blank("Your research history starts here",
              "Ask a question in Research Studio or add a PDF to give the agents a document source.")
    for item in history["records"]:
        with st.container(border=True):
            st.text(item["query"])
            with st.container(horizontal=True, vertical_alignment="center"):
                status(item["status"])
                st.caption(timestamp(item["created_at"]))
                st.caption(f'{item["execution_time_seconds"]:.2f} s')
                if item["cache_hit"]:
                    st.badge("Cached")
                if st.button("Open", key=item["id"], type="tertiary", icon=":material/arrow_forward:"):
                    st.session_state.selected = item["id"]
                    st.switch_page("views/library.py")
with distribution:
    st.subheader("Run status")
    with st.container(key="summary", border=True):
        st.caption("All research runs")
        for label, count in counts.items():
            st.progress(min(1.0, count / total) if total else 0.0, text=f"{label.title()}  ·  {count}")
