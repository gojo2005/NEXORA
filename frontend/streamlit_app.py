"""NEXORA Research Intelligence Studio entry point."""

from pathlib import Path
from time import time

import streamlit as st

from frontend.api_client import API
from frontend.components import LOGO, sidebar
from frontend.sse_client import APIError
from frontend.state import initialize, poll


st.set_page_config(layout="wide", page_icon=LOGO)
initialize(st.session_state)
poll(st.session_state)
st.html(Path(__file__).with_name("styles.css"))

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/space_dashboard:", default=True),
    st.Page("views/studio.py", title="Research Studio", icon=":material/neurology:"),
    st.Page("views/knowledge.py", title="Knowledge Base", icon=":material/folder_open:"),
    st.Page("views/library.py", title="Research Library", icon=":material/history:"),
    st.Page("views/reports.py", title="Reports", icon=":material/description:"),
    st.Page("views/settings.py", title="Settings", icon=":material/tune:")
]
page = st.navigation(pages, position="hidden")
if "configuration_error" in st.session_state:
    st.error(st.session_state.configuration_error)
    st.stop()
if "research_api" in st.session_state and st.session_state.research_api.expires_at <= time():
    st.session_state.clear()
    initialize(st.session_state)
    st.session_state.notice = "Your previous session expired. A new anonymous session is ready."
if "research_api" not in st.session_state:
    client = API(st.session_state.backend)
    try:
        client.start_session(st.context.ip_address)
    except APIError as error:
        st.error(str(error))
        if st.button("Try again"):
            st.rerun()
        st.stop()
    st.session_state.research_api = client

sidebar(pages)
if "notice" in st.session_state:
    st.success(st.session_state.pop("notice"))
try:
    page.run()
except APIError as error:
    st.error(str(error), icon=":material/cloud_off:")
    if st.button("Try again", icon=":material/refresh:"):
        st.session_state.reads.clear()
        st.rerun()
