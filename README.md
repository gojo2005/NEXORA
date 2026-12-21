<p align="center">
  <img src="shared/nexora.svg" alt="NEXORA logo" width="120" />
</p>

# NEXORA

[Live Demo](https://nexora-frontend-3d0u.onrender.com/)

### Cloud-Native Multi-Agent Research with Hybrid Retrieval and Multimodal PDF Analysis

NEXORA is a research application that combines web search, academic literature, and uploaded PDFs into cited reports. Ask a question, watch progress and findings stream in, then revisit the result or export it as PDF or Markdown.

It evolved from NEXUS to solve a specific engineering problem: running heavyweight embedding and reranking models locally consumed too much backend memory. NEXORA moves that inference to hosted services, keeping the FastAPI backend small while retaining dense, lexical, and cross-encoder retrieval over uploaded documents.

## Key Features

- **Quick and Deep Research:** A LangGraph supervisor plans each run and orchestrates the agents it needs.
- **Four selectable agents:** Web, Academic, Document, and Multimodal. A run may use only a subset.
- **Hybrid PDF retrieval:** Native text, tables, and visual descriptions are searchable with dense and BM25 retrieval.
- **Cited synthesis:** Streamed progress and findings, research history, and PDF or Markdown exports.
- **Anonymous sessions:** Visitors open the dashboard directly, with no manual access tokens. Workspaces, documents, history, and reports are isolated per session.
- **Caching and limits:** Upstash Redis caching and backend-enforced usage limits.

## System Architecture

The diagram shows the logical request flow. Progress and draft text stream over SSE while the run executes. Redis and SQLite support the backend and sit outside the agent chain.

```mermaid
flowchart LR
    UI["Streamlit dashboard"] --> API["FastAPI backend"]
    API --> SUP["LangGraph supervisor"]
    SUP -->|"selected by plan"| WEB["Web agent"]
    SUP -->|"selected by plan"| ACA["Academic agent"]
    SUP -->|"selected by plan"| DOC["Document agent"]
    SUP -->|"selected by plan"| MM["Multimodal agent"]
    WEB --> EV["Evidence collection"]
    ACA --> EV
    DOC --> EV
    MM --> EV
    EV --> SYN["Groq synthesis and citation validation"]
    SYN --> FINAL["Final cited result"]
    FINAL --> EXP["PDF and Markdown exports"]
    SUP -.->|"progress"| SSE["SSE stream: progress and draft text"]
    EV -.->|"progress"| SSE
    SYN -.->|"draft chunks"| SSE
    SSE -.-> UI
    API -.-> REDIS[("Upstash Redis")]
    API -.-> SQL[("SQLite")]
```

## Ingestion, Hybrid Retrieval, and Caching

### Document ingestion

- PyMuPDF extracts native text, tables, and visual regions.
- Table-aware extraction keeps published table labels and page references where recoverable.
- Selected visuals are analyzed with Groq Vision. Free-only OpenRouter and optional Gemini serve as fallbacks; Gemini is disabled by default.
- Searchable chunks carry document, page, and modality metadata. Pinecone hosts the dense embeddings and searchable text in a single document index.

### Hybrid retrieval

- **Dense search:** Pinecone-hosted `llama-text-embed-v2` produces 1,024-dimensional embeddings, searched by cosine similarity.
- **Lexical search:** Pinecone native BM25 runs over the stored text. Both branches query the same index within the authorized workspace scope.
- **Fusion:** Reciprocal Rank Fusion (RRF) adds a reciprocal-rank contribution from each result list, giving a boost to chunks that rank highly in both.
- **Reranking:** Pinecone-hosted `bge-reranker-v2-m3`, a cross-encoder, scores each query–passage pair. If reranking is unavailable, the pipeline keeps the RRF ordering and shows a warning.
- **Parent context:** Selected chunks are expanded with surrounding context before use as evidence.

```mermaid
flowchart TD
    subgraph ING["Ingestion path"]
        direction LR
        PDF["PDF upload"] --> EXT["PyMuPDF extraction"]
        EXT --> VIS["Selected visuals to hosted vision"]
        EXT --> CH["Text, table, and visual chunks with metadata"]
        VIS --> CH
        CH --> EMB["Hosted embeddings and searchable text"]
    end

    EMB --> IDX[("Pinecone index")]

    subgraph QRY["Query path"]
        direction LR
        Q["User query"] --> DENSE["Hosted query embedding → dense search"]
        Q --> BM["BM25 lexical search"]
        DENSE --> RRF["RRF"]
        BM --> RRF
        RRF --> RR["BGE reranking"]
        RR --> PC["Parent-context expansion"]
        RRF -.->|"reranker unavailable"| PC
        PC --> EVD["Cited evidence"]
    end

    IDX --> DENSE
    IDX --> BM
```

### Caching and isolation

Upstash Redis supports research-response caching, query embedding and retrieval caching, search and vision caches, and rate limiting. SQLite holds local workspace and research metadata. Force Refresh bypasses cached research. Session isolation applies to workspaces, documents, history, reports, and cached results.

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.11 |
| Orchestration and models | LangGraph, LangChain, Groq |
| Backend and frontend | FastAPI, Uvicorn, Streamlit |
| Streaming | Server-Sent Events (SSE) |
| Retrieval | Pinecone Starter, `llama-text-embed-v2`, native BM25, RRF, `bge-reranker-v2-m3` |
| PDF processing | PyMuPDF |
| Vision | Groq Vision, free-only OpenRouter fallback, optional Gemini |
| Cache and metadata | Upstash Redis, SQLite |
| Deployment | Render Free for the FastAPI backend and Streamlit frontend, hosted as separate web services |

## Validation and Limitations

| Check | Result |
|---|---|
| Live integration tests | Covered Pinecone dense search, BM25, RRF and BGE reranking, Upstash Redis, and Groq text and vision |
| Offline tests | Phase 12.6 passed 67 targeted tests with mocked providers |
| Table retrieval | Manual testing then confirmed retrieval and answering from Table 2 in the ResNet paper |
| Manual checks | Passed for figure interpretation, architecture comparison, exact arXiv ID lookup, cache hits, Force Refresh, PDF and Markdown exports, and anonymous session isolation |
| Memory (historical, local) | One bounded live Windows test measured a **218.99 MiB peak backend working set**, from before later changes. Linux and Render runtime memory remain unverified |

**Limitations**

- A broad multi-paper comparison returned no academic results, so broad academic discovery remains a limitation.
- OpenRouter's free fallback returned HTTP 503 and 429 during testing. Gemini remained disabled.
- NEXORA is deployed on Render Free. The first visit after inactivity may take longer while the services wake up. Spin-downs, restarts, and redeploys can erase local SQLite data and uploaded PDFs, so download any reports you want to keep.

## Screenshots

![NEXORA Research Studio showing a cited research result](docs/screenshots/02-research-studio.png)

[View the screenshot gallery](docs/screenshots/)

## Installation and Execution

Run from the repository root in Windows PowerShell.

**Set up the environment:**

```powershell
py -3.11 -m venv venv
.\venv\python.exe -m pip install -r requirements-backend.txt -r frontend/requirements.txt
```

**Create the environment file.** Run this only if `.env.nexora` does not already exist:

```powershell
if (-not (Test-Path -LiteralPath '.env.nexora')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env.nexora'
}
```

Existing users should keep their configured `.env.nexora`. Groq and Pinecone credentials belong on the backend, and Upstash credentials are needed when Redis is enabled. Keep secrets out of Git.

A fresh Pinecone project can initialize its index once, after configuring its key:

```powershell
.\venv\python.exe -m app.rag.pinecone_client
```

**Backend terminal:**

```powershell
.\venv\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
```

**Frontend terminal:**

```powershell
$env:NEXORA_API_URL = "http://127.0.0.1:8000"
.\venv\python.exe -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Dashboard: http://127.0.0.1:8501  
Backend health: http://127.0.0.1:8000/health

## Author

**Prithvi Raj Mukhiya**  
Electronics and Communication Engineering, IIIT Kota  
Interests include Generative AI, LLM systems, Retrieval-Augmented Generation, Agentic AI, Machine Learning, and AI Engineering.

<!-- Screenshot note: the image link above assumes you rename your chosen screenshot to docs/screenshots/02-research-studio.png. If you keep the original filename (e.g. "Screenshot 2026-12-20 154542.png"), update the link to match, URL-encoding spaces as %20. -->
