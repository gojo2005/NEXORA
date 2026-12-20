"""Compose a question and follow a single session-owned research stream."""

import streamlit as st

from frontend.components import api, heading, workflow, workspace_picker
from frontend.state import poll, submit
from frontend.viewer import findings, result_view


def example(question):
    st.session_state.question = question


@st.fragment(run_every=0.35)
def live():
    poll(st.session_state)
    run = st.session_state.run
    if not run.active:
        st.rerun()
    main, rail = st.columns([1.85, 1], gap="medium")
    with main:
        st.subheader("Live findings")
        st.text(run.query)
        if run.answer:
            st.caption("Provisional text · citations are processed at completion")
            findings(run.answer, streaming=True)
        else:
            st.info("The answer will appear here as the synthesizer writes it.")
    with rail:
        st.progress(run.progress / 100, text=run.stage)
        if run.research_id:
            st.caption("Run " + run.research_id)
        workflow(run.plan, run.tasks.values())


state = st.session_state
run = state.run
busy = bool(run and run.active)
heading("Research Studio", "Investigate a question across public sources and your own documents.",
        "Multi-agent research")

if busy:
    live()
    st.stop()

left, right = st.columns([1.85, 1], gap="medium")
with left:
    if run:
        if st.button("Edit question", icon=":material/edit_note:"):
            state.run = None
            st.rerun()
        if run.malformed:
            st.warning(f"Skipped {run.malformed} unreadable stream events.")
        if run.error:
            st.error(run.error)
            if run.research_id:
                st.text("Research ID  " + run.research_id)
                if st.button("Check saved result"):
                    state.selected = run.research_id
                    st.switch_page("views/library.py")
            if run.answer:
                with st.expander("Incomplete draft · unverified"):
                    findings(run.answer)
        elif run.result:
            result_view(run.result, request_seconds=run.request_seconds)
    else:
        with st.container(key="composer", border=True, gap="small"):
            question = st.text_area(
                "Research question", height=142, max_chars=5000, key="question", persist_state="session",
                placeholder="What would you like to understand?"
            )
            mode = st.segmented_control(
                "Research depth", ["quick", "deep"], default="quick", required=True,
                format_func=lambda m: m.title() + " Research", width="stretch", key="depth",
                persist_state="session", help="Quick plans up to two tasks. Deep can plan up to six."
            )
            workspace = workspace_picker("studio_workspace")
            with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                force = st.toggle("Force refresh", help="Bypass previously cached research.")
                if st.button("Start research", type="primary", icon=":material/arrow_forward:",
                             icon_position="right", key="start"):
                    if len(question.strip()) < 3:
                        st.warning("Enter a question of at least three characters.")
                    elif submit(state, api(), {
                        "query": question.strip(), "mode": mode, "force_refresh": force,
                        "workspace_id": workspace["id"] if workspace else None
                    }):
                        st.rerun()
        st.markdown("#### Try a question")
        for i, sample in enumerate([
            "How does hybrid retrieval improve research accuracy?",
            "Compare sodium-ion and lithium-ion batteries for grid storage.",
            "What are the main findings and limitations of my uploaded papers?"
        ]):
            st.button(sample, key=f"sample_{i}", on_click=example, args=(sample,),
                      icon=":material/north_west:", width="stretch", wrap=True)
with right:
    with st.container(key="panel", border=True):
        st.markdown("#### Research workflow")
        if run and run.result:
            result = run.result
            workflow(result["plan"], result["agent_executions"], result["cache_hit"])
            st.caption(f'{result["metrics"]["evidence_used"]} evidence items used')
        elif run:
            workflow(run.plan, run.tasks.values())
        else:
            workflow()
            st.divider()
            st.caption("The plan and individual task statuses appear here when research starts.")
