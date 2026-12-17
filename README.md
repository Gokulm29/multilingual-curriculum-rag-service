# EduNex | Multilingual Curriculum RAG Service

**The next era of learning.**

A containerized retrieval-augmented generation (RAG) service for Tamil Nadu State Board Class 10 sample textbook chapters. Developed for the Blended Pedagogy Junior Generative AI Engineer assessment. The service answers English, Tamil and code-mixed Tanglish questions using curriculum evidence with explicit review status, textbook citations and mathematical notation. EduNex provides an optional Streamlit interface; the FastAPI service is independently usable.

## Architecture diagram

The system separates document preparation from student-facing retrieval. Chat searches a single active Qdrant collection through the `curriculum_active` alias, with review status retained in metadata.

![EduNex system architecture](docs/images/system-architecture.webp)

The illustration is a simplified overview. In the actual implementation, review status distinguishes manually reviewed from automatically checked evidence within the same index, insufficient evidence triggers refusal, and the API uses a bounded concurrency gate rather than per-user rate limiting. Any verified-only labels in the illustration are legacy labels; current chat can use clear automatically checked evidence. The 10,000+ student capacity is a future design target.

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

The supplied sample chapters, not the full Class 10 syllabus, form the dataset. Automated processing covers all pages; human review is tracked separately from automated checks.

| Subject | PDF pages | Automatically processed | Manually verified | Pending manual review |
|---|---:|---:|---:|---:|
| English | 19 | 19 | 11 | 8 |
| Tamil | 13 | 13 | 2 | 11 |
| Tamil-medium mathematics | 15 | 15 | 1 | 14 |
| **Total** | **47** | **47** | **14** | **33** |

### Automated processing and validation

All 47 pages underwent the automated pipeline: layout-aware extraction and OCR, Unicode cleanup and corruption checks, mathematical symbol and equation candidate analysis, quality and metadata validation, semantic chunking and token-limit checks. Automated checks identify potential issues; they do not certify factual accuracy or replace manual comparison with the source.

| Evidence status within `curriculum_active` | Child vectors |
|---|---:|
| Source-reviewed | 36 |
| Automatically checked, pending manual review | 72 |
| **Total** | **108** |

The remaining 33 pages are pending manual review, not unprocessed. Chat can retrieve both categories, subject to relevance and metadata checks. Prompts prefer reviewed evidence when equally relevant and require refusal when necessary evidence is unclear. A `verified_only` metadata filter remains available internally; no duplicate verified index is needed.

### Extraction and chunking

- Native PDF text and layout blocks are inspected; Tamil/poor-quality text can use Tesseract OCR. Reading-order heuristics address multi-column pages.
- Unicode NFC normalization and control-character cleanup preserve Tamil script. Mathematical symbol recovery and geometric equation reconstruction produce candidates for review rather than silently replacing uncertain formulas.
- Human review records preserve source identity, corrected text, printed page, chapter and section. PDF page and printed textbook page are distinct.
- Parent chunks target approximately 800 characters with a soft 150-character overlap and 1,200-character limit; protected content such as poems and worked examples is kept together where possible. Token-bounded child chunks target 450 tokens and respect the 512-token embedding limit. Parent context is recovered after retrieval. Cross-page stanza/example reconstruction is not guaranteed.
- Metadata includes subject, medium, language, standard, chapter, section, content type, source, PDF page, printed page, verification status and stable identifiers. Some automatically extracted metadata remains provisional.

### Retrieval and generation

Normalized E5 query/passage embeddings support multilingual dense search. Unicode-aware BM25 adds lexical evidence. Metadata filters restrict both paths; RRF combines ranks (constant 60). The multilingual cross-encoder reranks candidates (10 candidates, up to 4 parent contexts). A configurable relevance threshold (demonstration setting -3.5) and evidence metadata gate reject insufficient evidence.

The LLM receives selected textbook passages and instructions for age-appropriate, source-grounded answers. Responses are checked for structured format, valid citation IDs, language and mathematical formatting. Tamil mathematics prompts request given values, rule, calculation and answer. Optional semantic verification is disabled by default because additional calls caused rate-limit failures during testing. Citation validity is not proof of factual entailment. Tanglish normalization may itself consume tokens before retrieval.

## Challenges faced and technical trade-offs

The following decisions reflect issues encountered during development and testing, rather than proposed features. The priority was to preserve textbook meaning and avoid presenting uncertain extraction or retrieval results as reliable student answers.

| Challenge faced | Solution implemented | Technical trade-off / remaining limitation |
|---|---|---|
| Tamil PDF text was not reliably extractable using native text alone. | Inspect native text and layout, and use Tesseract Tamil OCR when needed. | OCR improves access to scanned content but adds processing time and can misrecognize characters or reading order. |
| Tamil Unicode and PDF control characters affected text quality. | Apply NFC normalization, remove unwanted control characters and check for corrupted text. | Conservative cleanup preserves meaningful script characters but cannot recover every incorrect glyph. |
| Mathematical symbols and two-dimensional equations were difficult to recover from PDF text. | Generate symbol recovery and geometry-based equation reconstruction candidates for human review. | Avoiding automatic replacement reduces the risk of changing mathematical meaning, but requires manual verification and limits usable coverage. |
| Automated quality checks could not establish that extracted passages matched the textbook exactly. | Maintain a single active index with explicit review-status metadata and evidence checks. | All 47 pages were processed, but only 14 are manually verified. Broader retrieval coverage comes with residual OCR and factual risks on the 33 unreviewed pages. |
| Fixed-size chunks can break poems, formulas and worked examples. | Use protected parent chunks, token-bounded child chunks and parent-context recovery after retrieval. | Larger context preserves meaning but increases token usage; cross-page reconstruction is not guaranteed. |
| English, Tamil and code-mixed queries may use different wording from the source passage. | Combine multilingual E5 embeddings, Unicode-aware BM25, metadata filters, RRF and cross-encoder reranking. Normalize Tanglish queries where needed. | Additional retrieval and normalization stages cost time or tokens; relevant evidence may still be missed. |
| Tanglish literature answers were sometimes unnatural or unfaithful to the source. | Compare direct generation with a two-stage English-to-Tanglish approach, then restore direct generation. | Both approaches yielded only 1/3 manually acceptable answers in a small comparison; two-stage generation consumed more tokens (13,399 versus 8,321). The language-quality issue remains open. |
| A Tamil mathematics request failed language validation despite the need for symbolic calculations. | Refine the mathematics prompt and validation logic to support given values, rule, calculation and answer with LaTeX. | Strict validation helps prevent unsuitable responses but can reject usable answers. A later source scan identified corrupted Unicode in `generation/prompt_builder.py`; restoring Tamil labels and math symbols was followed by a successful targeted UI retest. The full suite was not rerun. |
| Hosted inference rate limits affected additional semantic verification calls. | Use bounded retries, controlled errors and optional semantic verification, disabled by default. | Fewer model calls reduce quota pressure and latency, but citation and format checks alone cannot establish factual entailment. |
| Cold model loading and simultaneous requests strained local resources. | Persist model caches and Qdrant data, offload blocking work and use a bounded single-worker concurrency gate. | Resource protection limits throughput; first requests may be slow and overloaded requests may return HTTP 503. Production-scale capacity remains untested. |

These trade-offs are intentional prototype decisions. Further improvements should prioritize manual evidence coverage, Tamil/Tanglish answer quality, confirmed retrieval labels and repeatable end-to-end testing before production scaling.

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

Edit `.env` locally. Supply `GROQ_API_KEY`, a strong unique `INGEST_ADMIN_KEY`, and set `ALLOW_EXTERNAL_TEXTBOOK_INFERENCE=true` only when authorized. Use `QDRANT_COLLECTION=curriculum_active` (the active alias). Never commit `.env`.

Place the original three supplied PDFs under `data/raw/` and the matching `reviewed_pages.json` and `source_manifest.json` under `data/processed/`. Obtain these artifacts securely from the assessment author/project owner. Bootstrap validates SHA-256 fingerprints and reviewed page identities; arbitrary replacement PDFs cannot reuse the old review records. A new corpus needs a new review and matching manifest before startup.

```powershell
docker compose up -d --build
docker compose logs -f api
```

Bootstrap waits for Qdrant, validates inputs, initializes the active alias and ingests if its collection is empty. Existing nonempty active data is preserved. An unused empty bootstrap collection is removed after successful promotion. First startup and first query can take substantially longer due to ingestion/model downloads. The combined fresh-container startup has not been independently regression-tested end to end; fresh bootstrap against an isolated Qdrant instance and existing-volume Docker startup were tested separately.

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
| GET | `/health` | Readiness, Qdrant connectivity, total vector count and configuration status |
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

Use Swagger for the admin ingestion request with `X-Admin-Key`. Ingestion stages one new physical collection, validates counts and source fingerprints, and switches the active alias atomically. Old nonempty collections are retained by default; historical collections were explicitly cleaned up in the tested local deployment. Avoid reindexing unnecessarily. The async API offloads blocking work to a thread pool; a single-worker bounded concurrency gate protects local resources. Structured logs and controlled retries expose operational failures.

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

### Automated checks and observed testing

| Check | Observed result |
|---|---|
| Document processing | 47/47 pages processed |
| Retrieval evaluation | 12/12 executed; 10 expected acceptances and 2 expected rejections |
| Historical answer evaluation | 11/12 functional successes (91.67%) |
| Citation metadata and token tracking | 9/9 answered cases passed |
| Qdrant outage and recovery | Controlled failure and successful recovery |
| Concurrency smoke test | 4 normal responses and 1 HTTP 503 across 5 simultaneous requests |

These are historical automated evaluation and operational test results, not a claim of full semantic accuracy or production-scale capacity. Diagnostic scripts are standalone modules rather than a comprehensive pytest suite.

### Latest single-index regression checks

| Check | Observed result |
|---|---|
| Active Qdrant index | 108 vectors: 36 reviewed, 72 automatically checked |
| Hybrid retrieval diagnostics | 9 cases executed; metadata and verified-only isolation checks passed |
| Reranking diagnostics | 8 cases executed; footer filtering, parent deduplication and metadata checks passed |
| Unseen-query relevance gate | 9/10 expected decisions (4/4 in-scope, 5/6 out-of-scope) |
| False acceptance follow-up | Windows installation query passed retrieval gate but generation refused for insufficient evidence |
| Docker API smoke test | 5 requests: 3 answered, 1 refused, 1 provider-rate-limit error; mathematics retest answered |
| Isolated fresh bootstrap | 47 pages, 14 reviewed pages, 108 vectors; approximately 116.16 s total |
| Empty bootstrap cleanup | Verified on isolated Qdrant; active alias retained |
| Docker rebuild and health | Healthy, Qdrant connected, 108 vectors |
| Final Tamil mathematics UI retest | Correct Cartesian products in both directions, Tamil response, rendered equations and reviewed citation |

The final UI retest used `openai/gpt-oss-120b`: total latency 14.96 s (retrieval 13.67 s, generation 1.29 s), 5,377 input tokens and 298 output tokens (5,675 total). This was a first request after rebuild, not a warm-latency benchmark. Citation displayed: chapter உறவுகளும் சார்புகளும், section 1.3 கார்டீசியன் பெருக்கல், printed/PDF page 3. The answer included given values, rule, calculation and result, although equations were repeated and the steps could be more readable.

The previous UI attempt failed Tamil language validation and its retry hit HTTP 429. UTF-8 correction restored 78 Tamil characters and four multiplication symbols in the prompt source, with zero occurrences of the scanned mojibake markers. The subsequent UI request succeeded without changing validation thresholds. This does not establish that all future language failures or provider rate limits are resolved.

These are targeted regression checks, not a full post-fix semantic evaluation. The 90% gate decision rate is based on ten queries only; it is not answer accuracy.

### Historical answer evaluation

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

Targeted follow-up: direct Tanglish generation and English-to-Tanglish two-stage generation each produced 3/3 HTTP successes but only 1/3 manually acceptable answers. Two-stage tokens increased from 8,321 to 13,399; direct generation was restored. A Tamil mathematics UI request initially failed language validation; after targeted prompt/validator changes the same request returned a correct step-by-step solution with LaTeX and citations. The complete suite was not rerun after that patch; the latest single-index checks above are separate.

Core UI checks covered English, Tamil, mathematics, Tanglish mathematics, citations, analytics, refusal, new conversation and history restoration. A Qdrant outage returned a controlled failure and recovered after restart. Five simultaneous requests produced four normal responses and one HTTP 503; this is a small concurrency smoke test, not a load benchmark.

Run diagnostic modules from the repository root, with local backend dependencies and matching data/configuration available:

```powershell
python -m compileall tests
python -m tests.test_metadata
python -m tests.test_embeddings
python -m tests.test_hybrid_retrieval
python -m tests.test_reranking
```

Other diagnostic modules cover extraction, extraction quality, LLM connectivity and RAG. Some write local reports or require live provider access. These are standalone scripts, not a comprehensive automated pytest suite. After relocation, compilation and metadata execution were verified; hybrid retrieval and reranking were subsequently rerun during the single-index migration. Historical evaluation reports contain textbook excerpts and should be shared privately if authorized.

## Proposed scaling architecture: 10,000+ concurrent students

The current service runs with a single API worker, CPU-based retrieval models and hosted Groq generation. It is a working prototype, not a deployment tested with 10,000 students. The following design explains how it could be extended for production.

![Proposed scaling architecture](docs/images/proposed-scaling-architecture.webp)

> **Diagram clarification:** Kubernetes, Redis-style caching, replicated Qdrant, distributed sparse search, CDN/WAF and centralized monitoring are proposed enhancements. The current extraction pipeline uses native PDF extraction and Tesseract OCR, not a VLM. CPU/GPU batching and replicated inference are future options, subject to hosting capabilities; Groq batching is not implemented. Student responses must follow retrieval, relevance gating, generation and validation, not bypass them. Atomic Qdrant alias promotion is already implemented locally; distributed locking is not.

### How the system would handle more students

| Scaling strategy | How it works and why it helps |
|---|---|
| Load balancing and API replicas | A gateway distributes student requests across multiple FastAPI instances instead of sending all traffic to one worker. Kubernetes is one possible way to add or remove replicas as demand changes. |
| Separate ingestion and chat | Textbook extraction and indexing run in background workers so they do not compete directly with student chat requests. A distributed lock prevents conflicting index updates. Build and validate a new index before atomically switching the active version, keeping the old index available until the new one is ready. |
| Shared caching | Reuse normalized queries, embeddings and verified retrieval results for repeated questions. Cache keys include corpus version, language and relevant filters so results from an old textbook version or another subject are not reused incorrectly. |
| Efficient retrieval | Share embedding and reranking workers, batch compatible CPU/GPU operations and replace process-local BM25 scanning with a scalable sparse index. Replicate Qdrant for availability and distribute retrieval workload where appropriate. |
| Controlled inference | Use a bounded inference queue, timeouts and backpressure to prevent overload. Batch inference where the serving platform supports it, and respect model-provider request and token quotas. |
| Fair access | Authenticate students and apply per-user rate limits and usage quotas so one user cannot consume all available capacity. |
| Reliable deployment | Collect shared logs, metrics and traces; use readiness probes and rolling deployments. Autoscale based on queue depth, measured latency and resource utilization. |

### Capacity estimation — a simple example

Being online at the same time does not mean every student submits a question at the same instant. Consider the following illustrative workload:

| Assumption or calculation | Value |
|---|---:|
| Active students | 10,000 |
| Questions per student | 1 per minute |
| Average incoming request rate | 10,000 / 60 = approximately 167 requests/second |
| Hypothetical mean time in the system | 3 seconds |
| Estimated average in-flight requests (Little's law) | 166.67 × 3 = approximately 500 |

In this example, the system would receive around 167 requests every second on average and have around 500 requests in progress, including waiting and processing if the assumed time includes both. This is a planning calculation under steady-state assumptions, not a measured throughput result or a required number of model workers. Sudden traffic bursts may be much higher.

### Latency and performance validation

Before deciding how many servers or inference workers are needed, benchmark realistic English, Tamil and Tanglish questions across subjects, including mathematics. Compare cold and warm model/cache conditions and record:

- p50 (median), p95 and p99 end-to-end latency, plus retrieval and generation timings.
- Request throughput, queue depth, error rates and resource usage.
- Model token throughput, provider quotas and behavior during peak traffic bursts.

Use these measurements to size replicas, tune batching and queues, and set autoscaling thresholds. Free hosted inference quotas cannot be assumed sufficient for this workload. No production latency or availability guarantee is claimed.

**Status:** Conceptual production design — not implemented or load-tested at this scale. The existing five-request concurrency smoke test is not evidence of 10,000-student capacity.

## Limitations and security

- Only 14/47 pages are manually verified; the other 33 are searchable after automated checks, with residual extraction risks. Tamil OCR and mathematical layout recovery need further review.
- Tamil and Tanglish literature fluency and factual faithfulness remain imperfect. Valid citations and source verification do not guarantee answer correctness. Semantic auditing is optional and adds latency/token costs.
- Language validation can reject otherwise usable responses. Final targeted mathematics retest passed, but universal reliability is not established.
- Single-worker concurrency, external rate limits, cold model startup, and no distributed ingestion lock limit production readiness.
- No durable student history, full authentication system, or production-scale load test is implemented. Keep the service local until appropriate authentication, TLS, access controls and operational safeguards are added.
- Keep secrets, private PDFs, reviewed text, generated reports and model caches outside the public repository. Rotate any exposed credentials. Confirm authorization for external inference and private artifact sharing.

