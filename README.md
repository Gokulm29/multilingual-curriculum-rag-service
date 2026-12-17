# EduNex | Multilingual Curriculum RAG Service

**The next era of learning.**

A containerized retrieval-augmented generation (RAG) service for Tamil Nadu State Board Class 10 sample textbook chapters. Developed for the Blended Pedagogy Junior Generative AI Engineer assessment. The service answers English, Tamil and code-mixed Tanglish questions using reviewed curriculum evidence, textbook citations and mathematical notation. EduNex provides an optional Streamlit interface; the FastAPI service is independently usable.

## Architecture

```mermaid
flowchart TD
    UI[EduNex Streamlit or REST client] --> API[FastAPI validation and bounded request queue]
    API -->|POST /ingest admin only| ING[Layout-aware PDF extraction and OCR]
    PDF[Original PDFs and reviewed page records] --> ING
    ING --> CLEAN[Unicode cleanup and equation candidates]
    CLEAN --> CH[Semantic parent chunks and token-bounded children]
    CH --> EMB[Multilingual E5 embeddings]
    EMB --> DB[(Qdrant development and verified aliases)]
    API -->|POST /chat| N[Language detection and Tanglish query normalization]
    N --> H[Dense search and BM25 with metadata filters]
    DB --> H
    H --> R[RRF fusion and multilingual cross-encoder reranking]
    R --> P[Parent context recovery and relevance gate]
    P -->|Insufficient evidence| F[Refusal]
    P -->|Verified evidence| L[GPT-OSS 120B via Groq]
    L --> V[Structured response, language, math and citation validation]
    V --> O[Answer or controlled error]
    F --> API
    O --> API
    API --> UI
```

## Technology stack

| Layer | Technology |
|---|---|
| Runtime | Python 3.11, FastAPI, Pydantic, Uvicorn |
| Extraction | PyMuPDF, pdfplumber, Tesseract English/Tamil OCR |
| Embeddings | `intfloat/multilingual-e5-small`, 384 dimensions, CPU |
| Retrieval | Qdrant cosine similarity, BM25, reciprocal rank fusion (RRF) |
| Reranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, CPU |
| Generation | `openai/gpt-oss-120b` through Groq hosted inference |
| Interface | Streamlit, custom CSS, LaTeX rendering |
| Deployment | Docker Compose, persistent Qdrant and model-cache volumes |

Extraction and retrieval run locally using open-source tools and publicly available model weights. Generation uses an open-weight model on an external provider, not a locally hosted 120B model. Hosted access, quotas and terms depend on the provider. Model and dependency license terms should be checked before redistribution; this repository does not redistribute model weights or grant rights to textbook material.

## Dataset and evidence policy

The supplied sample chapters, not the full Class 10 syllabus, form the dataset.

| Subject | PDF pages | Manually reviewed pages |
|---|---:|---:|
| English | 19 | 11 |
| Tamil | 13 | 2 |
| Tamil-medium mathematics | 15 | 1 |
| Total | 47 | 14 |

The development index contains 108 child vectors; the verified index contains 36. The remaining 33 pages are pending review. Chat uses verified evidence only; development indexing does not imply answer eligibility.

### Extraction and chunking

- Native PDF text and layout blocks are inspected; Tamil/poor-quality text can use Tesseract OCR. Reading-order heuristics address multi-column pages.
- Unicode NFC normalization and control-character cleanup preserve Tamil script. Mathematical symbol recovery and geometric equation reconstruction produce candidates for review rather than silently replacing uncertain formulas.
- Human review records preserve source identity, corrected text, printed page, chapter and section. PDF page and printed textbook page are distinct.
- Parent chunks target approximately 800 characters with a soft 150-character overlap and 1,200-character limit; protected content such as poems and worked examples is kept together where possible. Token-bounded child chunks target 450 tokens and respect the 512-token embedding limit. Parent context is recovered after retrieval. Cross-page stanza/example reconstruction is not guaranteed.
- Metadata includes subject, medium, language, standard, chapter, section, content type, source, PDF page, printed page, verification status and stable identifiers. Some development metadata remains provisional.

### Retrieval and generation

Normalized E5 query/passage embeddings support multilingual dense search. Unicode-aware BM25 adds lexical evidence. Metadata filters restrict both paths; RRF combines ranks (constant 60). The multilingual cross-encoder reranks candidates (10 candidates, up to 4 parent contexts). A configurable relevance threshold (demonstration setting -3.5) and verified metadata gate reject insufficient evidence.

The LLM receives selected textbook passages and instructions for age-appropriate, source-grounded answers. Responses are checked for structured format, valid citation IDs, language and mathematical formatting. Tamil mathematics prompts request given values, rule, calculation and answer. Optional semantic verification is disabled by default because additional calls caused rate-limit failures during testing. Citation validity is not proof of factual entailment. Tanglish normalization may itself consume tokens before retrieval.

## Run locally

### Prerequisites

- Docker Desktop / Docker Compose and internet access for image/model downloads.
- Python 3.11 for optional local UI and diagnostic scripts.
- A Groq API key for generation, and authorization to send retrieved textbook excerpts to the external provider.
- Original authorized input PDFs and matching review artifacts. These private files are intentionally excluded from Git.

From the repository root (Windows PowerShell):

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally. Supply `GROQ_API_KEY`, a strong unique `INGEST_ADMIN_KEY`, and set `ALLOW_EXTERNAL_TEXTBOOK_INFERENCE=true` only when authorized. Keep collection alias names consistent with existing volumes. Never commit `.env`.

Place the original three supplied PDFs under `data/raw/` and the matching `reviewed_pages.json` and `source_manifest.json` under `data/processed/`. Obtain these artifacts securely from the assessment author/project owner. Bootstrap validates SHA-256 fingerprints and reviewed page identities; arbitrary replacement PDFs cannot reuse the old review records. A new corpus needs a new review and matching manifest before startup.

```powershell
docker compose up -d --build
docker compose logs -f api
```

Bootstrap waits for Qdrant, validates inputs, initializes missing aliases and ingests if the indexes are empty. Existing nonempty indexes are preserved. First startup and first query can take substantially longer due to ingestion/model downloads. The combined fresh-container startup has not been independently regression-tested end to end; fresh bootstrap against an isolated Qdrant instance and existing-volume Docker startup were tested separately.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Swagger: http://127.0.0.1:8000/docs. Qdrant HTTP: http://127.0.0.1:6335. Services bind to loopback on the host. Docker uses internal Qdrant port 6333. Stop with `docker compose down`; do not use `-v` unless intentionally deleting persisted indexes and cached models.

### Optional EduNex UI

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ui.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. The default API URL is `http://127.0.0.1:8000` (override with `CURRICULUM_API_URL`). Select curriculum and response language. The UI displays source pages, latency and token usage. Conversation history is session-local, not durable storage or multi-turn retrieval context.

For local backend diagnostics, install CPU PyTorch separately using `python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu`, then `python -m pip install -r requirements.txt`. Local extraction additionally requires Tesseract on PATH with `eng`, `tam` and `osd` language data. Docker is the recommended backend execution path.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Readiness, Qdrant connectivity, index counts and configuration status |
| POST | `/chat` | Validated curriculum query and grounded response |
| POST | `/ingest` | Admin-protected reindex of configured local source files; not arbitrary PDF upload |

Example request:

```json
{"query":"Why was the young seagull afraid to fly?","subject":"english","response_language":"english"}
```

```powershell
$body = @{query='Why was the young seagull afraid to fly?'; subject='english'; response_language='english'} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType 'application/json' -Body $body
```

`query` is required (1–1000 characters after validation); optional filters include subject, medium and chapter. Response languages: `auto`, `english`, `tamil`, `tanglish`. Responses include status, answer, reason, response language, citations, model, prompt/completion/total tokens and retrieval/generation/total latency. Insufficient evidence returns a refusal rather than invented citations. Validation errors use HTTP 422; temporary processing failures may return HTTP 503.

Use Swagger for the admin ingestion request with `X-Admin-Key`. Ingestion stages new collections, validates counts and source fingerprints, and switches active aliases atomically. Old collections are retained. Avoid reindexing unnecessarily. The async API offloads blocking work to a thread pool; a single-worker bounded concurrency gate protects local resources. Structured logs and controlled retries expose operational failures.

## Repository layout

```text
api/          REST schemas, service and ingestion orchestration
config/       Configuration
ingestion/   PDF, OCR, cleanup, review, metadata and chunking modules
retrieval/    Embeddings, Qdrant, BM25, fusion and reranking
generation/  Prompting, inference, validation and RAG orchestration
utils/        Shared utilities
evaluation/   Retrieval and answer evaluation scripts
tests/       Standalone diagnostic modules
frontend/     CSS and branding assets
data/        Private inputs and generated artifacts (local only)
streamlit_app.py
bootstrap.py
Dockerfile
docker-compose.yml
```

## Evaluation and reproducibility

The historical 12-query answer evaluation (before the final Tamil mathematics validator patch) recorded **11/12 functional successes (91.67%)**, including 9/10 in-scope answers and 2/2 expected refusals. The 9 answered cases passed citation metadata and token tracking checks. Total token consumption was 23,052 including the failed request; mean client latency was approximately 4.00 seconds, including the initial cold request. Requests were paced 60 seconds apart; this is not a throughput benchmark or semantic accuracy score.

| Representative query | Expected behavior | Observed testing |
|---|---|---|
| Why was the young seagull afraid to fly? | Fear of sea below and wings not supporting him | Answered; later UI example correct |
| How did the mother seagull make him fly? | Fish out of reach, hunger-driven dive | Answered; some unsupported details observed |
| அன்னை மொழியே கவிதையின் கருத்தை விளக்குக. | Tamil poem explanation and citations | Answered; fluency needs improvement |
| Tamil language special qualities (prose) | Relevant prose evidence or refusal | Retrieval evaluation label provisional; not equivalent to poem case |
| What is Cartesian product? | Definition and ordered pairs | Answered |
| A={1,2}, B={3,4}; find A×B | Four correct ordered pairs | Answered |
| n(A)=3, n(B)=4; find n(A×B) | 12 | Answered |
| English question on Tamil-medium mathematics | English explanation grounded in Tamil evidence | Answered; minor formatting issue observed |
| English seagull question, Tamil response | Tamil explanation | Answered |
| Young seagull yen parakka bayapattathu? | Faithful Tanglish explanation | Historical 503; later responses fluent/faithful inconsistently |
| How does a car engine work? | Refusal without citations | Passed |
| Tamil question about cricket World Cup winners | Refusal without citations | Passed |

Retrieval evaluation executed 12 cases with 10 expected acceptances and two expected rejections; only three provisional page labels were scored (hit/recall 1.0, MRR 0.8333). No confirmed page-label accuracy estimate is available. The historical retrieval prose case and answer poetry case differ; do not treat them as an identical paired benchmark.

Targeted follow-up: direct Tanglish generation and English-to-Tanglish two-stage generation each produced 3/3 HTTP successes but only 1/3 manually acceptable answers. Two-stage tokens increased from 8,321 to 13,399; direct generation was restored. A Tamil mathematics UI request initially failed language validation; after targeted prompt/validator changes the same request returned a correct step-by-step solution with LaTeX and citations. The complete suite was not rerun after that patch.

Core UI checks covered English, Tamil, mathematics, Tanglish mathematics, citations, analytics, refusal, new conversation and history restoration. A Qdrant outage returned a controlled failure and recovered after restart. Five simultaneous requests produced four normal responses and one HTTP 503; this is a small concurrency smoke test, not a load benchmark.

Run diagnostic modules from the repository root, with local backend dependencies and matching data/configuration available:

```powershell
python -m compileall tests
python -m tests.test_metadata
python -m tests.test_embeddings
python -m tests.test_hybrid_retrieval
python -m tests.test_reranking
```

Other diagnostic modules cover extraction, extraction quality, LLM connectivity and RAG. Some write local reports or require live provider access. These are standalone scripts, not a comprehensive automated pytest suite. After relocation, compilation and metadata execution were verified; the other seven scripts were not rerun. Historical evaluation reports contain textbook excerpts and should be shared privately if authorized.

## Scaling design: 10,000+ concurrent students

The current deployment is a single-worker CPU prototype. The following is a proposed production architecture, not implemented capacity or measured performance.

```mermaid
flowchart LR
    U[Students] --> G[API gateway and rate limits]
    G --> A[Horizontal stateless API replicas]
    A --> C[(Redis cache)]
    A --> E[Shared batched embedding and reranking workers]
    E --> Q[(Replicated Qdrant cluster)]
    A --> L[Quota-aware inference queue and model pool]
    I[Background ingestion workers and distributed lock] --> Q
    A --> M[Metrics, traces and alerts]
    L --> M
```

Separate ingestion from serving; use a distributed lock and atomic index promotion. Cache normalized queries, embeddings and verified retrieval results keyed by corpus version and language. Batch CPU/GPU model work and cap queues with timeouts and backpressure. Replace process-local BM25 scanning with a scalable sparse index. Apply per-user rate limits, authentication and quotas. Use shared observability, readiness probes, rolling deployment and autoscaling based on queue depth and measured latency. Benchmark realistic language/subject mixes, cold/warm cache, p50/p95/p99 latency, errors and provider quotas before sizing.

For illustration, 10,000 active students submitting one question per minute imply about 167 requests/s on average, not 10,000 simultaneous model calls. At a hypothetical 3-second mean service time, Little's law gives about 500 in-flight requests at that rate. Peak bursts, token throughput and external provider limits must be measured separately. Free inference quotas cannot be assumed sufficient.

## Limitations and security

- Only 14/47 pages are manually verified; coverage is intentionally restricted. Tamil OCR and mathematical layout recovery need further review.
- Tamil and Tanglish literature fluency and factual faithfulness remain imperfect. Valid citations and source verification do not guarantee answer correctness. Semantic auditing is optional and adds latency/token costs.
- Language validation can reject otherwise usable responses. Final targeted mathematics retest passed, but universal reliability is not established.
- Single-worker concurrency, external rate limits, cold model startup, and no distributed ingestion lock limit production readiness.
- No durable student history, full authentication system, or production-scale load test is implemented. Keep the service local until appropriate authentication, TLS, access controls and operational safeguards are added.
- Keep secrets, private PDFs, reviewed text, generated reports and model caches outside the public repository. Rotate any exposed credentials. Confirm authorization for external inference and private artifact sharing.

