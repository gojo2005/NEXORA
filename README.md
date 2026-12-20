<p align="center">
  <img src="shared/nexora.svg" width="88" height="88" alt="NEXORA logo">
</p>

<h1 align="center">NEXORA</h1>

<p align="center"><strong>Multi-agent research across the web, academic papers and private PDF workspaces</strong></p>
<p align="center">
  <img src="docs/stack.svg" alt="Python 3.11 · LangGraph orchestration · SSE streaming">
</p>

Open **Overview** directly. No registration or login is needed. A temporary anonymous session keeps your work separate from other visitors. Download any reports you want to keep before leaving.

NEXORA turns a research question into a plan, gathers evidence with specialized workers and writes a cited answer. Follow progress in Streamlit, inspect the sources behind a finding, then export the report as Markdown or PDF.

**Example question** · “How does the trend in Figure 2 on page 6 compare with the findings in recent arXiv papers on battery degradation?”

Answering that question by hand involves switching between a PDF viewer, search results and paper abstracts. A text search can miss the chart, and a summary can lose the page reference. NEXORA keeps page numbers, filenames and source links with the evidence so readers can check the comparison.

[Architecture](#system-architecture) · [Local setup](#local-setup) · [API](#api-reference) · [Validation](#validation-and-memory) · [Deployment](#deployment-plan) · [Screenshot guide](docs/screenshots/README.md)

## What you can do

| Studio page | Main capability |
| --- | --- |
| **Overview** | Review recent questions, run statuses, workspace counts and the cache hit rate. |
| **Research Studio** | Select Quick or Deep, attach a workspace and watch the plan, worker progress and answer stream. |
| **Knowledge Base** | Manage PDFs and inspect individual retrieval results with reranking and parent expansion controls. |
| **Research Library** | Filter past runs by workspace, mode or status and revisit their evidence and limitations. |
| **Reports** | Preview completed or partial results and download Markdown or PDF exports. |
| **Settings** | Inspect provider configuration, cache statistics and workspace invalidation controls. |

## System architecture

The Streamlit process talks to FastAPI over HTTP. FastAPI checks the anonymous session before parsing private requests and holds research capacity through the end of a stream. The backend owns provider credentials, storage and orchestration.

```mermaid
flowchart TD
    UI["Streamlit studio"] -->|Open anonymous session| S["FastAPI session registry"]
    S -->|HttpOnly cookie| UI
    UI -->|Session requests| API["FastAPI session and quota checks"]
    API --> S
    S --> LEDGER["SQLite expiry and cleanup queue"]
    API -.-> CACHE["Optional Redis over TLS"]
    API -->|JSON, SSE or downloads| UI
    API --> RUN["Research and history"]
    API --> DOC["PDF ingestion and retrieval"]
    API --> REP["Report generation"]
    RUN --> GRAPH["LangGraph workflow"]
    GRAPH --> SEARCH["DDGS, Wikipedia and arXiv"]
    GRAPH --> MODEL["Groq text generation"]
    GRAPH --> VISION["Groq vision and optional providers"]
    GRAPH --> DOC
    DOC --> VISION
    DOC --> PC["Pinecone document index and inference"]
    RUN --> DB["SQLite per session"]
    GRAPH --> DB
    REP --> DB
    DOC --> DB
    DOC --> DISK["PDFs, tables and page images"]
    RUN -.-> CACHE
    DOC -.-> CACHE
```

| Layer | Technology and responsibility |
| --- | --- |
| Client | Streamlit, HTTPX and a session-local event queue for live updates |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic and Server-Sent Events (SSE) |
| Orchestration | LangGraph state, dynamic task dispatch and SQLite checkpoints, with LangChain Core tools and Groq chat models |
| Document processing | PyMuPDF, Pillow, hosted vision and OCR, with optional OpenRouter and Gemini paths |
| Retrieval | Pinecone hosted embeddings, native BM25 and BGE reranking, with Python rank fusion and context expansion |
| Persistence and caching | SQLite, local files and optional Upstash-compatible Redis |
| Export and quality | ReportLab, Markdown, pytest, offline provider doubles and GitHub Actions |

### Multi-agent workflow

Each valid submission creates a history record, including a cache hit. On a miss, the supervisor requests a structured plan, filters duplicate or ineligible tasks and uses a deterministic fallback if planning fails. LangGraph dispatches one `Send` per selected task. A worker type can run more than once.

```mermaid
flowchart TD
    B["Check Quick or Deep allowance and global daily budget"] --> Q["Validate workspace and create run"]
    Q --> C{"Reusable response and no refresh?"}
    C -->|Yes| HIT["Copy saved response into new run"]
    C -->|No| INIT["Initialize graph and check available documents"]
    INIT -->|Ready| PLAN["Supervisor plans and filters tasks"]
    INIT -->|Failed| SYN["Synthesizer and citation checks"]
    PLAN -->|No eligible task| SYN
    PLAN -->|Send| W["Web search and Wikipedia"]
    PLAN -->|Send| A["arXiv abstracts"]
    PLAN -->|Send| D["Document retrieval"]
    PLAN -->|Send| M["Multimodal page inspection"]
    W --> SYN
    A --> SYN
    D --> SYN
    M --> SYN
    SYN --> SAVE["Persist result and assess cache eligibility"]
    HIT --> OUT["Return JSON or final SSE event"]
    SAVE --> OUT
```

Document and multimodal tasks require eligible workspace documents. The visual worker can reuse an indexed description or inspect up to three selected pages. The synthesizer balances source types and checks `[S1]`, `【S1】` and standalone `(S1)` markers against the current evidence map outside math and code. A document answer missing a requested table citation stays partial and ineligible for reuse. Citation validation checks source identity. It cannot prove every claim. Streamed text is provisional until the final event. Failed workers, insufficient evidence or generation failures can produce partial or failed runs.

| Mode | Maximum tasks | Source limit for synthesis | Evidence budget | Typical use |
| --- | ---: | ---: | ---: | --- |
| Quick | 2 | 10 | 16,000 characters | A focused question or a specific page |
| Deep | 6 | 24 | 40,000 characters | A comparison across several sources |

These are ceilings. `MAX_RESEARCH_TASKS` can lower either limit. By default, each graph runs up to two agent tasks concurrently.

### Hybrid retrieval

The document worker and retrieval playground use the [same pipeline](app/rag/hybrid_retriever.py). Dense and keyword searches run in sequence against the same workspace. Both restrict matches to active document IDs.

```mermaid
flowchart TD
    Q["Query and session workspace"] --> S["Resolve namespace and active documents"]
    S --> D["Dense search with hosted query embedding"]
    D --> B["Native BM25 search on body text"]
    D -->|Dense ranks| F["Reciprocal Rank Fusion by chunk ID"]
    B -->|Keyword ranks| F
    F --> A{"Explicit table missing?"}
    A -->|Yes| N["Check authorized original on up to three targeted pages"]
    N --> R{"Reranking requested and available?"}
    A -->|No| R
    R -->|Yes| G["BGE reranker v2 M3"]
    R -->|No| P["Prioritize matching tables, pages and figures"]
    G -->|Scored results| P
    G -->|Failure uses fused order| P
    P --> L["Keep top K child matches"]
    L --> E{"Expand parents?"}
    E -->|Yes| T["Merge children under each parent"]
    E -->|No| O["Return ranked evidence and source metadata"]
    T --> O
```

1. Pinecone embeds the query with `llama-text-embed-v2` and retrieves up to 20 semantic matches. Native BM25 retrieves up to 20 lexical matches, useful for exact terms and figure labels.
2. Reciprocal Rank Fusion adds `1 / (60 + rank)` for each list containing a chunk. This lets both rankings contribute even when their raw scores use different scales.
3. The hosted `bge-reranker-v2-m3` model can reorder the candidates. If requested reranking fails, the API retains fused ranks and includes a warning. Exact published table matches, page references and figure captions get priority before truncation.
4. The playground defaults to five matches. Optional parent expansion restores surrounding text and groups matching children from the same document and parent.

**Finding tables** · Try `Table 2 on page 5`, `Tables 1 and 2` or a phrase from the caption. Include the filename when several papers use the same number. The [reference matcher](app/rag/references.py) uses the printed label and page metadata. If an explicit table drops out of both search lists, the [native fallback](app/rag/table_lookup.py) can read up to three pages per lookup from eligible originals in the current session and workspace. It uses the requested page or an ingestion locator. Caption-only matching depends on indexed candidates.

**Earlier uploads** · An explicit page can work immediately if the original is available. For new structured chunks and identifier-only lookup, upload the same PDF to a new workspace. The original workspace skips duplicate file hashes. Reprocessing consumes upload quota and hosted inference, and the old index remains unchanged. Force Refresh alone does not reindex a document.

### Multimodal PDF ingestion

```mermaid
flowchart TD
    U["PDF and workspace"] --> V["Validate file, size, encryption and pages"]
    V --> DUP{"Same file hash in workspace?"}
    DUP -->|Yes| OLD["Return existing record"]
    DUP -->|No| SAVE["Check index credentials and save PDF"]
    SAVE --> PDF["PyMuPDF page analysis"]
    PDF --> T["Combine rules, grids, word alignment and captions"]
    T --> TXT["Extract native text outside tables"]
    PDF --> IMG["Detect raster images and vector graphics"]
    IMG -->|Eligible scans| OCR["Vision transcription if OCR enabled"]
    IMG -->|Other eligible visuals| VIS["Describe page if vision enabled"]
    TXT --> CH["Create parent and child chunks"]
    T -->|Save CSV and preserve labeled rows| CH
    OCR -->|Usable text| CH
    VIS -->|Usable descriptions| CH
    CH --> REG["Record session namespace for cleanup"]
    REG --> EMB["Embed and upsert batches of up to 32"]
    EMB --> CHECK["Poll Pinecone for write visibility"]
    CHECK --> META["Update SQLite status and invalidate workspace cache"]
```

The parser checks for low-text raster scans and bounds page renders to a 1,600-pixel longest edge. It reuses identical page descriptions during ingestion. The default text chunk size is 1,000 characters with 200 characters of overlap. Text parents use twice the child size. The [layout extractor](app/ingestion/table_layout.py) checks local alignment, adjoining captions and figure labels before accepting table regions. Uncertain regions remain available as native text. Small tables stay whole. Larger tables repeat the caption and headings at row boundaries, with the complete table as the parent where feasible. Merged cells and mathematical notation may flatten in Markdown. Scans still depend on vision.

Groq is the default vision provider. With a key and the fallback switch enabled, OpenRouter accepts only free model routes with zero price caps. Gemini is optional and disabled by default. Every provider attempt, including a retry or fallback, counts toward `MAX_VISION_CALLS` (10 per document). Upload OCR and vision together use at most `MAX_INGESTION_VISION_CALLS` (5). Research can use the entire unspent balance. On ordinary reads, cached descriptions and exact native table results require no new vision calls. Missing visual evidence generates warnings. A PDF with usable text may still be indexed as partial. Empty extractions or unconfirmed writes fail ingestion.

### Redis caching and recovery

SQLite decides whether a research response may be reused. The key includes the session and database identity, query, mode, workspace document fingerprint and model settings. A Redis response must match a valid SQLite entry. This keeps deleted or invalidated results from reappearing after an outage.

| Cached item | Default Redis lifetime | Scope or condition |
| --- | ---: | --- |
| Research answer | 1 hour | Original completed run with citations and successful workers |
| Eligible partial answer | 5 minutes | Only the synthesis context limit reduced coverage |
| Successful search | 15 minutes | Session, tool, query and result limit |
| Query embedding | 1 hour | Session, embedding model and query |
| Dense or BM25 matches | 10 minutes | Workspace, active documents, query, search type and limit |
| Visual description | 24 hours | Session, image, prompt, provider and model |

**Force Refresh** bypasses cache reads and may consume additional quota. After a Redis failure, the backend pauses Redis operations for 30 seconds. SQLite, local vision files and the SQLite quota ledger remain available. Clearing the research cache removes admission entries. Lower-level Redis entries expire separately, and session cleanup removes local vision files.

## Local setup

### 1. Install the dependencies

Use Python 3.11. From a fresh Windows checkout with Conda available, create a project-local environment. Skip the `conda create` line if `venv` already exists.

```powershell
Set-Location D:\NEXORA
conda create --prefix .\venv python=3.11 pip
.\venv\python.exe -m pip install -r requirements.txt
.\venv\python.exe -m pip check
```

[requirements.txt](requirements.txt) combines the [backend](requirements-backend.txt) and [frontend](frontend/requirements.txt) packages with test and profiling tools. The two services can also be installed independently. Run all commands from the repository root.

### 2. Configure backend services

The backend loads `.env.nexora`. Use [.env.example](.env.example) as a template. Environment variables take precedence. In a new checkout, copy the template once.

```powershell
if (-not (Test-Path -LiteralPath .env.nexora)) {
    Copy-Item -LiteralPath .env.example -Destination .env.nexora
}
```

Open `.env.nexora` privately and add keys only for the services you intend to use. Restart the backend after changing settings. Visitors can explore Overview and manage empty workspaces without provider keys.

| Backend variable | Purpose |
| --- | --- |
| `SESSION_TTL_HOURS` | Fixed anonymous session lifetime. Defaults to 24 hours, configurable from 1 to 168. |
| `GROQ_API_KEY` | Structured planning, synthesis and primary vision. Defaults are `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`. Verify account access before use. |
| `PINECONE_API_KEY`, `PINECONE_INDEX` | Document ingestion and retrieval. Default index name is `nexora-docs-v1`. Set `RERANK_PROVIDER=disabled` to skip hosted reranking. |
| `REDIS_ENABLED`, `REDIS_URL` | Optional locally. Set the flag to `true` with a TLS `rediss://` connection URL for Redis. An HTTP REST URL is incompatible. |
| `OPENROUTER_API_KEY` | Optional vision fallback. `VISION_OPENROUTER_FALLBACK` defaults to `true` and needs a key. |
| `GOOGLE_API_KEY` | Optional Gemini vision. Explicitly enable `VISION_GEMINI_FALLBACK` or select `VISION_PROVIDER=gemini` to use it. |
| `APP_ENV`, `LOG_LEVEL` | Development and INFO by default. See [central settings](app/config.py) for paths, budgets and timeouts. |

**Pinecone setup** · Use a compatible document index with a 1,024-dimensional cosine field named `embedding` and an English full-text field named `body`. Startup does not create resources. For a new project only, review the [provisioning helper](app/rag/pinecone_client.py) and account limits before intentionally running `python -m app.rag.pinecone_client`. It can create a managed index in AWS `us-east-1` and consumes provider resources. Skip this step for an existing compatible index or offline tests.

### 3. Start the backend and frontend

Start one API worker in the first PowerShell terminal.

```powershell
.\venv\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log --no-proxy-headers
```

In a second terminal, point Streamlit at the API. The URL is a frontend process setting.

```powershell
Set-Location D:\NEXORA
$env:NEXORA_API_URL = "http://127.0.0.1:8000"
.\venv\python.exe -m streamlit run frontend/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Check `http://127.0.0.1:8000/health` and open `http://127.0.0.1:8501`. Overview opens automatically. In **Knowledge Base**, create a workspace. For document research, index a shareable PDF, review any warnings and select its workspace in **Research Studio**. A research submission can call providers even if no PDF is attached.

## Anonymous sessions and privacy

- The [API](app/security.py) issues a fresh 256-bit random cookie. Streamlit stores it in server-side session state across page changes and reruns. It stays out of URLs, browser forms and rendered content. Production cookies use Secure, HttpOnly and SameSite Strict. Remote API addresses require HTTPS.
- The [session registry](app/storage/sessions.py) looks up a digest of the cookie on every private request. Visitor hints and workspace IDs never choose an owner. SQLite databases, checkpoints and document files use session-specific directories. Redis keys and Pinecone namespaces include the session and random database identity. Pinecone searches also filter by workspace and active document IDs.
- Sessions expire after 24 hours by default. Closing or reloading the browser can lose access sooner. A fresh session cannot recover the previous history. Existing installations keep earlier data on disk without attaching it to any visitor.
- A cleanup worker runs at startup and every five minutes while the API is running. It skips active requests and removes expired local data in batches. It tracks Pinecone namespaces before upload and requests deletion only after the owning session is gone. Failed requests remain queued for retry. Redis values expire separately by TTL.
- Research questions, evidence, PDF text and selected page images can leave the machine. Turning off upload OCR and vision still allows later visual research to send pages. Use only documents approved for the configured services. Keep provider credentials on the backend.
- Retrieved text is untrusted. Review cited passages, numerical claims and visual descriptions against originals. Citation ID checks establish a link to a source. They cannot establish that the source supports every claim.

| Default operating limit | Value |
| --- | --- |
| Per visitor per fixed UTC hour | 5 Quick, 2 Deep, 2 PDF uploads and 10 direct retrievals |
| Across all visitors per UTC day | 30 research requests across both modes, 10 PDF uploads and 60 direct retrievals |
| Per API process | 2 active research requests, 1 upload and 2 direct retrievals |
| Per research graph | 2 concurrent agent tasks |
| Per document | 10 MiB, 30 pages, 512 indexed chunks and 10 vision attempts, including at most 5 during ingestion |
| Session creation | 60 per connecting peer per hour and 300 globally per day |
| Workspace creation and document deletion | 10 each per visitor per hour, 300 creations and 100 deletions globally per day |

Regular and streaming submissions use the same [quota checks](app/quotas.py). Cache hits, Force Refresh and some rejected requests consume budget. An atomic Redis operation checks the applicable windows. A SQLite ledger records usage and enforces limits during Redis outages. These are request budgets. A single run may call multiple providers.

Streamlit makes HTTP requests on behalf of browsers. It sends a hash of its observed visitor address when available to group repeat visits. This hint is advisory and cannot establish identity. Without a hint, visitors share the connecting peer’s visitor bucket. Separate peer caps default to three times each hourly visitor allowance, covering changes to the hint. The API uses the socket peer with proxy-header processing disabled. Neither new sessions nor different addresses reset the global daily budget. Shared networks and proxies can cause visitors to share limits.

## API reference

`GET /`, `GET /health` and `POST /sessions` are public. Streamlit manages the cookie automatically. For a direct API client, use a private cookie jar, call `POST /sessions` once and retain the cookie for subsequent calls. Missing, unknown or expired sessions return HTTP 401. Start a new session without replaying previous writes. Write requests require `Content-Length`. Use JSON except for multipart PDF uploads.

| Method | Path | Function |
| --- | --- | --- |
| GET | `/`, `/health` | Application metadata, liveness and upload limits |
| POST | `/sessions` | Create an anonymous session with a server-issued cookie and return the expiration time |
| GET | `/providers` | Configuration and recent Redis availability, without provider probes |
| GET, POST | `/workspaces` | List or create workspaces |
| GET, PATCH, DELETE | `/workspaces/{workspace_id}` | Read, edit or delete a workspace after removing its documents |
| POST | `/documents/upload` | Multipart `file`, `workspace_id`, `enable_ocr` and `enable_vision` |
| GET, DELETE | `/documents/{workspace_id}` for GET, `/documents/{document_id}` for DELETE | List workspace documents or remove one document |
| POST | `/documents/retrieve` | Hybrid search with `top_k`, `use_reranking` and `expand_parents` |
| POST | `/research`, `/research/stream` | Submit `query`, `mode`, optional `workspace_id` and `force_refresh`. Receive JSON or SSE |
| GET | `/research/history`, `/research/history/{research_id}`, `/research/history/{research_id}/response` | Filter runs, inspect metadata or load a saved response |
| DELETE | `/research/history/{research_id}` | Remove an inactive history record |
| GET, POST | `/research/cache/stats` for GET, `/research/cache/cleanup` for POST | Inspect counters or prune expired entries |
| DELETE | `/research/cache`, `/research/cache/workspace/{workspace_id}` | Clear session or workspace response cache |
| GET | `/reports/{research_id}`, with optional `/markdown` or `/pdf` suffix | Retrieve a structured report or download an export |

For HTTP 429, respect `Retry-After` when present. Check research history before repeating an interrupted submission. The frontend does not automatically replay a POST.

## Validation and memory

These observations come from local validation. The bounded live checks used external services from a local backend. Render has **not been deployed**.

| Scope | Observed result |
| --- | --- |
| Migration | 153 offline tests passed |
| Final validation before this audit | 10 focused regression tests passed |
| Repository audit | 14 targeted offline tests passed after the audit changes |
| Anonymous public access | 72 targeted offline tests passed, including session isolation, quotas, expiration, cleanup retries, SSE and report exports |
| Table and visual reliability | 67 targeted offline checks passed with mocked providers, including a local paper regression for exact rows, ranking and read-only recovery |
| Bounded live integrations | Pinecone, Upstash Redis, Groq text and Groq vision succeeded |
| Retrieval | Native BM25, dense search, reciprocal rank fusion and hosted BGE reranking verified |
| Peak backend memory | **218.99 MiB** during bounded local live testing |
| OpenRouter vision fallback | HTTP 503 and HTTP 429 observed. Successful fallback remains unverified |
| Gemini | Optional and disabled by default |

The test runs are separate and may overlap. The peak describes one bounded workload. Production capacity remains unmeasured. Hosted inference keeps model weights out of the API process. Bounded image rendering, batched writes, incremental text splitting and worker limits constrain memory use. The recorded peak predates the repository audit. No post-audit memory improvement is claimed.

Run the offline suite from the project root. Tests use temporary storage and provider doubles. The GitHub Actions [workflow](.github/workflows/ci.yml) also checks installed dependencies and compiles Python sources.

```powershell
.\venv\python.exe -m pytest -q
```

For a shorter check, select `tests/test_sessions.py`, `tests/test_cloud.py` and `tests/test_end_to_end.py`. The [evaluation guide](evaluation/README.md) separates local profiling from optional hosted benchmarks that consume quota. No production latency or retrieval-quality benchmark is claimed.

For table extraction and vision budgeting, run `python -m pytest -q tests/test_table_rag.py tests/test_paper_regression.py`. The optional paper test skips unless `NEXORA_TEST_PDF` points to a local copy of *Deep Residual Learning for Image Recognition* with Table 2 on PDF page 5. The repository does not include that paper. The test reads the PDF, writes derived assets to temporary test storage and mocks hosted services.

## Project layout

```text
app/
  agents/       Supervisor, four worker types and synthesizer
  api/          FastAPI routes
  graph/        LangGraph state, routing, nodes and checkpoints
  ingestion/    PDF extraction, page rendering and chunking
  prompts/      Planning, synthesis and visual instructions
  rag/          Pinecone, rank fusion, reranking and parent expansion
  reports/      Structured reports and export formats
  services/     Research execution, documents, caches and model clients
  storage/      SQLite repositories, files and Redis
  streaming/    SSE events, progress and transport
  tools/        Web, Wikipedia and arXiv search
  config.py     Settings and validation
  main.py       API entry point
  security.py   Session validation, request limits and capacity
  quotas.py     Hourly and daily budgets
frontend/       Streamlit pages, HTTP client and session state
shared/         Logo and Markdown math handling
evaluation/     Dataset, metrics and profiling scripts
tests/          Offline regression suite and provider doubles
docs/           Presentation assets and manual screenshot guide
render.yaml     Proposed backend deployment
```

## Deployment plan

The [Render blueprint](render.yaml) describes a single native Python web service on the free plan with automatic deployments off. Treat this as a proposed configuration until it has been tested on the host.

1. **Prepare storage.** The blueprint has no persistent disk. Treat SQLite databases, checkpoints, uploaded files and rendered pages as disposable. For durable use, plan persistent storage and verified backups before accepting important data.
2. **Configure the backend.** Review the Python 3.11.18 runtime and binary wheel availability. Set `APP_ENV=production` and supply `GROQ_API_KEY`, `PINECONE_API_KEY` and `REDIS_URL` through the host. The blueprint enables Redis. Check the index name and set optional vision secrets only if intended.
3. **Review build and start commands.** The build installs `requirements-backend.txt` with binary wheels only and runs `pip check`. Uvicorn listens on `0.0.0.0` at `$PORT` with one worker, access logs and proxy-header processing off, and `/health` as the liveness path.
4. **Host the frontend separately.** For Streamlit Community Cloud, select Python 3.11, `frontend/streamlit_app.py` and [frontend dependencies](frontend/requirements.txt). Keep the repository root available for `shared/`. Supply the deployed HTTPS backend address as `NEXORA_API_URL`. Keep provider keys on the API service. Serve both services over HTTPS.
5. **Validate before public use.** Check automatic session creation and expiration, verify isolation with two separate browser sessions and check SSE, PDF processing, exports, memory under load and recovery after restart. Provider-backed checks require an explicit quota budget.

## Known limitations

- Loss of ephemeral storage can erase sessions, local counters and pending deletion jobs. Redis cannot restore ownership. Keep the index name stable and reconcile orphaned namespaces against a verified inventory before removing any manually. If both quota stores are lost, the counters reset. Redis cannot reconstruct workspaces or originals.
- Local session files, cleanup and capacity controls require one worker. Multiple replicas need coordinated storage and concurrency controls.
- Web evidence can be limited to snippets. Academic evidence comes from arXiv metadata and abstracts, with no peer-review guarantee. Scans and complex charts can yield imperfect transcriptions.
- Provider outages, rate limits and indexing delays can cause partial results. Configuration indicators alone cannot confirm live availability.

## Future improvements

- Verify recovery from backups, including the mapping between SQLite records and Pinecone namespaces.
- Measure hosted memory, latency and retrieval quality on a documented workload with representative mixed PDFs.
- Add durable reconciliation for interrupted namespace cleanup and monitor retention across restarts.
- Coordinate session cleanup and capacity limits before scaling to multiple workers.

## License

A repository license has not yet been selected. Review the licensing terms of PyMuPDF and other dependencies before redistribution.
