"""Manage workspaces, index PDFs and inspect hybrid search results."""

import streamlit as st

from frontend.components import api, blank, confirm, heading, read, refresh, workspace_picker
from frontend.sse_client import APIError
from frontend.viewer import findings


heading("Knowledge Base", "Organize source documents and inspect the evidence retrieved from them.",
        "Document intelligence")
client = api()
state = st.session_state
with st.popover("Create workspace", icon=":material/create_new_folder:"):
    with st.form("create_workspace", clear_on_submit=True):
        name = st.text_input("Workspace name", max_chars=100)
        description = st.text_area("Description", max_chars=1000)
        if st.form_submit_button("Create", type="primary"):
            if name.strip():
                state.workspace = client.save_workspace(name, description)["id"]
                state.pop("knowledge_workspace", None)
                refresh("Workspace created.")
            else:
                st.warning("Enter a workspace name.")

workspace = workspace_picker("knowledge_workspace", optional=False)
if not workspace:
    blank("Create your first workspace", "Group related PDFs in a workspace to search them together.")
    st.stop()

uid = workspace["id"]
if workspace["description"]:
    st.text(workspace["description"])
with st.container(horizontal=True):
    with st.popover("Edit workspace", icon=":material/edit:"):
        with st.form("edit_" + uid):
            name = st.text_input("Name", workspace["name"], max_chars=100)
            description = st.text_area("Description", workspace["description"], max_chars=1000)
            if st.form_submit_button("Save changes"):
                if name.strip():
                    client.save_workspace(name, description, uid)
                    refresh("Workspace updated.")
                else:
                    st.warning("A workspace name is required.")
    if confirm("Delete workspace", "Delete " + workspace["name"] + "? Remove its documents first.",
               "delete_" + uid):
        client.delete_workspace(uid)
        state.workspace = None
        refresh("Workspace deleted.")

with st.container(key="collection"):
    files, playground = st.tabs(["Documents", "Retrieval playground"])
with files:
    limits = read(client.health)
    max_mb = limits["max_upload_size_mb"]
    max_pages = limits["max_pdf_pages"]
    with st.form("upload_" + uid, clear_on_submit=True):
        uploads = st.file_uploader(
            "Add PDF sources", type=["pdf"], accept_multiple_files=True, max_upload_size=max_mb
        )
        with st.container(horizontal=True):
            ocr = st.toggle("OCR for scanned pages", value=True)
            vision = st.toggle("Vision analysis", value=True, help="Enable before uploading to index figure descriptions.")
        st.caption(f"Up to {max_mb} MiB and {max_pages} pages per PDF. OCR and vision send selected pages "
                   "to external providers. Text and descriptions go to Pinecone. Later visual research "
                   "can send pages even when both upload options are off.")
        if st.form_submit_button("Upload and index", icon=":material/upload:", type="primary"):
            if not uploads:
                st.warning("Choose at least one PDF.")
            for file in uploads:
                try:
                    with st.spinner("Indexing document…"):
                        upload = client.upload(uid, file, ocr, vision)
                    state.reads.clear()
                    message = "Duplicate skipped" if upload["duplicate"] else upload["document"]["status"].title()
                    st.text(f"{message} · {file.name}")
                except APIError as error:
                    state.reads.clear()
                    st.text(file.name)
                    st.error(str(error))

    documents = read(client.documents, uid)
    st.markdown(f"#### Documents · {len(documents)}")
    if not documents:
        blank("No documents yet", "Upload a text or scanned PDF to start building this collection.")
    for doc in documents:
        with st.container(border=True):
            st.text(doc["filename"])
            info = doc["ingestion_result"]
            st.caption(f'{doc["status"].title()} · Pages {info.get("total_pages", "—")} · '
                       f'Chunks {info.get("total_chunks", "—")}')
            st.text(" · ".join(f"{k.title()} {v}" for k, v in info.get("modalities", {}).items()))
            figures = info.get("modalities", {}).get("image", 0)
            if figures:
                indexed = info.get("indexed_modalities", {}).get("image", 0)
                st.caption(f"{figures} visual assets · {indexed} indexed visual chunks")
            if info.get("message"):
                st.text(info["message"])
            for warning in info.get("warnings", []):
                st.text("Ingestion warning · " + warning)
            if confirm("Delete document", "Remove the file and indexed chunks for " + doc["filename"] + "?",
                       "remove_" + doc["id"]):
                client.delete_document(doc["id"])
                refresh("Document deleted.")

with playground:
    with st.form("retrieval_" + uid):
        query = st.text_input("Search this workspace", max_chars=5000)
        top_k = st.slider("Maximum results", 1, 20, 5)
        rerank = st.checkbox("Cross-encoder reranking", True)
        expand = st.checkbox("Expand parent context", True)
        search = st.form_submit_button("Retrieve evidence", type="primary", disabled=not documents)
    if search:
        if len(query.strip()) < 3:
            st.warning("Enter at least three characters.")
        else:
            with st.spinner("Searching the index…"):
                matches = client.retrieve(uid, query.strip(), top_k, rerank, expand)
            st.caption(f'Results {matches["total_results"]} · Raw retrieval scores')
            if matches["results"] and matches["results"][0].get("rerank_warning"):
                st.warning(matches["results"][0]["rerank_warning"])
            for item in matches["results"]:
                with st.container(border=True):
                    st.text(f'{item["filename"]} · Page {item["page"]} · {item["modality"]}')
                    findings(item["text"])
                    st.caption(" · ".join(
                        f"{label} {item[key]:.5g}" for key, label in [
                            ("dense_score", "Dense"), ("sparse_score", "BM25"),
                            ("rrf_score", "RRF"), ("rerank_score", "Reranker")
                        ] if item.get(key) is not None
                    ))
