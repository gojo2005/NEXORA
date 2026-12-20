"""Check provider configuration and manage private research caches."""
import streamlit as st

from frontend.components import api, confirm, heading, metrics, read, refresh

heading("Settings", "Review service status and manage this session’s cached research.", "System")
client = api()
st.subheader("Connected services")
st.caption("Configuration only. Availability and free quotas depend on each provider.")
with st.container(horizontal=True):
    for service, status in read(client.providers).items():
        st.badge(f"{service} · {status}", color="green" if status == "Configured" else "orange")
health = read(client.health)
st.text(f'Health  {health["status"]}')
st.subheader("Research cache")
stats = read(client.stats)
metrics([
    ("Hit rate", f'{stats["hit_rate"]:.1f}%' if stats["total_requests"] else "—"),
    ("Active entries", stats["active_entries"]), ("Expired entries", stats["expired_entries"]),
    ("Hits", stats["total_hits"]), ("Misses", stats["total_misses"])
])
st.caption(f'{stats["total_requests"]} lookups · {stats["total_writes"]} writes · '
           f'{stats["total_invalidations"]} invalidations')
with st.container(horizontal=True):
    if st.button("Clean expired entries"):
        count = client.cleanup()["deleted_entries"]
        refresh(f"Removed {count} expired entries.")
    if confirm("Clear cache", "Clear cached responses for this session?", "clear_all"):
        count = client.clear()["deleted_entries"]
        refresh(f"Cleared {count} cache entries.")
spaces = {w["id"]: w["name"] for w in read(client.workspaces)}
if spaces:
    uid = st.selectbox("Workspace cache", list(spaces), format_func=spaces.get)
    if confirm("Invalidate workspace cache", "Clear cached results for " + spaces[uid] + "?", "clear_" + uid):
        count = client.clear(uid)["deleted_entries"]
        refresh(f"Invalidated {count} entries.")
