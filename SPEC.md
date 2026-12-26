---
spec_id: SPEC-001
title: Banking Regulatory Compliance Assistant
version: 1.1.0
status: Implemented (PoC — Pending v1.1.0 Re-Eval)
methodology: Spec-Anchored SDD
author: Amin Kavousi
last_updated: 2026-12-26
---

# Banking Regulatory Compliance Assistant

## 1. Overview & Scope
A modular, configuration-driven regulatory compliance system for bank branch officers and support staff. It ingests large, heterogeneous collections of banking regulations—central bank circulars, partial amendments, internal institutional directives, tabular schedules, and compliance policies—and serves deterministic, citation-grounded answers via a standalone Python engine and REST API.

- **In-Scope:**
  - Single-turn Persian regulatory Q&A over arbitrary `.docx` (text + tables), `.csv`, and `.txt` corpora (including footnotes and Arabic/Persian script variations).
  - General temporal and normative conflict resolution across document effective dates and authority tiers, plus mandatory compliance overlays.
  - Pre-generation relevance thresholding, closed-schema JSON output, and explicit refusal (`unanswerable`) for out-of-corpus queries.
- **Out-of-Scope & Intentional `v1.0` PoC Trade-offs:**
  - **On-Premise Local Model Deployment (Hardware Constraint):** `v1.0` intentionally uses the `Gemini` API and external Python libraries due to local developer machine limits (no dedicated GPU); we explicitly recognize that **bank production permits self-hosted local models only** (`vLLM` / local `BGE-M3`, represented via interface `TODO` stubs).
  - **Custom Domain Chunker (Dataset Scale Constraint):** Due to the lack of a large-scale heterogeneous dataset to benchmark custom legal heuristics without overfitting, `v1.0` intentionally uses standard `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) rather than a custom-built chunker.
  - **Universal File Preprocessing & OCR:** Parsing scanned/native PDFs, images (`OCR`), `.xlsx`/`.doc` formats, and irregular layout reconstruction beyond `.docx`, `.csv`, and `.txt`.
  - **Live Document Lifecycle & Incremental Context Sync:** File upload/persistence storage, hot-reload file watchers, incremental chunk upsert/deletion, and live context updates without full batch re-indexing.
  - **Frontend UI / UX:** End-user web/mobile chat interface, document highlight viewer, and admin management dashboard.
  - **Authentication, RBAC & Audit Trails:** User login/SSO, role-based access control over confidential directives, rate limiting, and compliance audit logging.
  - **Multi-Turn Memory & Core-Banking Integration:** Conversational session history, real-time customer credit/cheque/account inquiries, and transaction execution.

---

## 2. Domain Rules & Behavioral Guardrails

### 2.1 General Regulatory Precedence Hierarchy
When multiple retrieved documents address the same topic, conflicts resolve strictly via these corpus-wide principles:
1. **Mandatory Compliance & AML Overlay:** Statutory compliance and Anti-Money Laundering obligations (e.g., transaction purpose logging or source-of-funds documentation thresholds) apply unconditionally on top of all operational payment caps.
2. **Stricter Institutional Policy:** Internal bank directives imposing stricter risk caps or temporary technical restrictions override broader central-bank ceilings (provided they never exceed central-bank maximums).
3. **Temporal Partial Supersession:** Newer amendments supersede older base circulars *only* on explicitly modified clauses; unmodified clauses of the base circular remain active.
4. **Formal over Informal Authority:** Official numbered circulars, directives, and schedules always supersede informal support notes or FAQs.

### 2.2 Behavioral Guardrails
- **ALWAYS** derive every figure, condition, and rule strictly from retrieved corpus chunks and cite exact `doc_id` + `section`.
- **ALWAYS** evaluate qualifying provisos (*tabsareh*), exception columns, and footnotes linked to articles or tables before stating eligibility.
- **CLARIFY / WARN** distinguish outcomes by customer tier/channel (or return `needs_clarification` if ambiguous) and surface applicable compliance overlays in `policy_notes`.
- **NEVER** hardcode document-specific rules, fabricate figures, extrapolate silent legal cases, or transmit confidential internal documents to external endpoints when `APP_ENV=on_premise`.

---

## 3. Core Use Cases

- **`UC-01` (Partial Amendment Resolution):** **GIVEN** an older base regulation, a newer partial amendment, and an outdated informal FAQ on the same service, **WHEN** a user queries current rules, **THEN** apply the amendment for modified clauses, retain the base regulation for unmodified clauses, and disregard stale FAQ statements.
- **`UC-02` (Institutional Override & Compliance Overlay):** **GIVEN** a general central-bank ceiling alongside a stricter internal bank directive and an independent compliance/AML rule, **WHEN** queried on transaction eligibility, **THEN** enforce the stricter internal bound and attach mandatory compliance requirements in `policy_notes`.
- **`UC-03` (Cross-Referenced Provisos & Footnotes):** **GIVEN** an article or eligibility table qualified by an intra-document proviso (*tabsareh*) or end-of-document footnote, **WHEN** a query triggers the qualifying condition, **THEN** resolve and apply the proviso/footnote constraint rather than returning the unqualified table row alone.
- **`UC-04` (Tabular Formula & Exception Lookup):** **GIVEN** structured schedule tables containing calculation formulas, min/max bounds, and exception notes, **WHEN** queried on a specific case or amount, **THEN** compute/apply both the bounded formula and any matching exception clause.
- **`UC-05` (Out-of-Domain Refusal):** **GIVEN** a query whose topic is absent from the indexed corpus, **WHEN** submitted, **THEN** filter via relevance threshold or refuse deterministically (`status = "unanswerable"`, `citations = []`).
- **`UC-06` (Underspecified Context):** **GIVEN** a query whose regulatory outcome depends on unstated parameters (e.g., customer tier or channel), **WHEN** submitted, **THEN** enumerate valid tiers explicitly or return `status = "needs_clarification"`, ensuring every `answered` claim carries `>= 1` verified citation.

---

## 4. Architecture, Tech Stack & Code Standards

### 4.1 Runtime Stack & Engineering Best Practices
- **Core Stack:** `Python 3.12+` (strict type annotations), `FastAPI` + `Pydantic v2` (`API` & contracts), `langchain-text-splitters` (`Chunking`), `NumPy` (`Vectorize` store), `python-docx` / standard `csv` (`Ingestion`), `google-genai` / `httpx` (`Models`).
- **Clean Code & Design Principles:**
  - **Corpus-Agnostic Generalization:** Zero document-specific IDs, filenames, or hardcoded legal exceptions anywhere in source code or prompts; all parsing, metadata extraction, cross-referencing, and ranking operate via general rules scalable to large corpora.
  - **SRP (Single Responsibility):** Every module, class, and function performs **one single domain operation** (no multi-purpose god-functions).
  - **DRY, KISS & YAGNI:** Shared logic lives once at its owning boundary; zero unused mode flags or speculative bloat. Unimplemented enterprise adapters carry explicit `TODO` stubs for long-term maintainability.
  - **Unidirectional Dependencies & Scoped Configs:** Imports flow strictly `api -> rag -> models`. A single root `.env` hydrates colocated `config.py` files per module.

### 4.2 Feature-Based Directory Structure

```text
rag/
├── SPEC.md
├── requirements.txt                 # Pinned runtime & test dependencies
├── .env.example                     # Documented root environment variables
├── src/
│   ├── models/                      # Adapter + Factory pattern (Gemini active; Local on-prem TODO stub)
│   │   ├── config.py                # Scoped LLM_*, EMBEDDING_*, APP_ENV privacy guard
│   │   ├── interfaces.py            # BaseLLMProvider, BaseEmbeddingProvider protocols
│   │   ├── factory.py               # Resolves active provider from models/config.py
│   │   ├── gemini.py                # Active PoC adapter (Gemini LLM + Gemini Embedding)
│   │   └── local_stub.py            # Interface-compliant On-Premise adapter (TODO stub for vLLM/Ollama)
│   ├── rag/                         # Core RAG domain engine (config.py, schemas.py)
│   │   ├── ingestion/               # Strategy + Factory Dispatcher per file format (.docx, .csv, .txt, .pdf TODO)
│   │   ├── preprocessing/           # Script/numeral canonicalization + generic block/footnote standardization
│   │   ├── chunking/                # Standard RecursiveCharacterTextSplitter + metadata header injector
│   │   ├── vectorize/               # Isolated sub-module: config.py, service.py, numpy_store.py
│   │   ├── retrieval/               # Hybrid Search: Persian-stemmed BM25 + Dense Vector -> RRF + diversity + cross-ref boost
│   │   └── pipeline/                # Score threshold gate -> grounded generation -> citation whitelist gate
│   └── api/                         # Thin FastAPI transport: config.py, app.py, routes.py
└── tests/
    ├── unit/                        # Isolated unit tests (normalization, chunking, guards, contracts)
    └── eval/                        # Benchmark evaluation runner
```

### 4.3 Root `.env` Contract & Scoped Module Config Ownership

Source documents live outside the repository (`CORPUS_DIR=../materials`) to keep data separate from source code. Every relative path (`CORPUS_DIR`, `VECTORIZE_PERSIST_DIR`) MUST resolve relative to the `rag/` project root, never the caller's working directory.

```ini
# Global & Models -> src/models/config.py
APP_ENV=poc_cloud                          # "poc_cloud" | "on_premise" (blocks cloud adapters when on_premise)
MODEL_PROVIDER=gemini                      # "gemini" (active PoC) | "local_onprem" (architectural TODO stub)
GEMINI_API_KEY=your_api_key_here
LLM_MODEL_NAME=gemini-3.5-flash-lite
LLM_TEMPERATURE=0.0
EMBEDDING_MODEL_NAME=gemini-embedding-001

# API Transport -> src/api/config.py
API_HOST=0.0.0.0
API_PORT=8080
API_MAX_TOP_K=20

# Core RAG -> src/rag/config.py
CORPUS_DIR=../materials
RAG_CHUNK_MAX_CHARS=700
RAG_CHUNK_OVERLAP=80
RAG_TOP_K=5
RAG_MIN_SCORE_THRESHOLD=0.20               # Normalized [0..1] relevance floor before calling LLM

# Vectorize -> src/rag/vectorize/config.py
VECTORIZE_PERSIST_DIR=./data/index
VECTORIZE_METRIC=cosine
```

| Module Config File | Owned Keys | Validation / Guard Responsibilities |
| :--- | :--- | :--- |
| `src/models/config.py` | `APP_ENV`, `MODEL_PROVIDER`, `GEMINI_API_KEY`, `LLM_MODEL_NAME`, `LLM_TEMPERATURE`, `EMBEDDING_MODEL_NAME` | Blocks cloud providers when `APP_ENV=on_premise`; requires non-empty key for `gemini`; bounds `0.0 <= LLM_TEMPERATURE <= 1.0`. |
| `src/rag/config.py` | `CORPUS_DIR`, `RAG_CHUNK_MAX_CHARS`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MIN_SCORE_THRESHOLD` | Resolves `CORPUS_DIR` relative to `rag/` root; enforces `overlap < max_chars`, `top_k >= 1`, `0.0 <= threshold <= 1.0`. |
| `src/rag/vectorize/config.py` | `VECTORIZE_PERSIST_DIR`, `VECTORIZE_METRIC` | Resolves `VECTORIZE_PERSIST_DIR` relative to `rag/` root; restricts metric to `cosine`. |
| `src/api/config.py` | `API_HOST`, `API_PORT`, `API_MAX_TOP_K` | Validates port range (`1..65535`) and upper bound on client-requested `top_k`. |

| Dimension | Laptop `PoC` (`APP_ENV=poc_cloud`) | Enterprise Production (`APP_ENV=on_premise`) |
| :--- | :--- | :--- |
| **Models (`src/models`)** | Cloud `Gemini` adapter over sample corpus. | Self-hosted `vLLM` (Open-Weight LLM) + local `BAAI/bge-m3` (+ GPU Cross-Encoder reranker). |
| **Storage & Security** | Local `NumPy` persisted store (`./data/index`). | Distributed `Qdrant/pgvector` (millions of chunks), egress blocked, RBAC & audit logs. |

### 4.4 Environment Setup & Executable Commands
All commands run from `rag/` inside an isolated Python `3.12+` virtual environment (`.venv/`, git-ignored):
- **Setup Venv & Install:** `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- **Ingest Corpus (CLI):** `PYTHONPATH=src .venv/bin/python -m rag.pipeline.cli --ingest`
- **Run API Server:** `PYTHONPATH=src .venv/bin/uvicorn api.app:app --host 0.0.0.0 --port 8080`
- **Run Unit Tests:** `PYTHONPATH=src .venv/bin/pytest tests/unit -q`
- **Run Evaluation Suite:** `PYTHONPATH=src .venv/bin/python -m tests.eval.run_eval`

---

## 5. Module Specifications

Each module follows: **Responsibilities & Guardrails** -> **Contract & Example** -> **Implementation & Tech (`How`)**.

---

### 5.1 Module: Model Providers (`src/models`)
- **Scoped Config (`src/models/config.py`):** Covers `APP_ENV`, `MODEL_PROVIDER`, `GEMINI_API_KEY`, `LLM_MODEL_NAME`, `LLM_TEMPERATURE`, `EMBEDDING_MODEL_NAME`.
- **Responsibilities & Guardrails:**
  - **Role:** Unified LLM and Embedding gateway using the **Adapter + Factory Pattern**.
  - **Must:** Own `models/config.py`; expose only `BaseLLMProvider` and `BaseEmbeddingProvider`; intentionally use the `Gemini` API adapter in `v1.0` to bypass local laptop GPU/RAM limitations while defining strict `LocalOnPrem` (`vLLM`/`Ollama`) `TODO` stubs because production strictly enforces local-only models.
  - **Must-Not:** Import from `rag/` or `api/`; leak vendor SDK types; allow external cloud URLs when `APP_ENV=on_premise`.
- **Contract & Example:**
  - **Interface:** `generate_json(system: str, prompt: str, schema: type) -> dict` | `embed(texts: list[str]) -> list[list[float]]`
  - **Fails:** `PrivacyViolationError`, `ProviderError`, `NotImplementedError` (on `TODO` stub invocation).
  - **Example:** Changing `MODEL_PROVIDER=gemini` -> `local_onprem` swaps runtime inference via `factory.py` with zero edits in `src/rag`.
- **Implementation & Tech (`How`):**
  - Python `Protocol`/`ABC`; `Gemini` client (`temperature = 0.0`, native JSON schema enforcement, `429` `RetryInfo`-aware backoff capped at `65s`, `25`-chunk embedding batches for Free Tier RPM/TPM limits); `local_stub.py` with `TODO` contract for on-premise `vLLM/BGE-M3`.

---

### 5.2 Module: Core RAG Engine (`src/rag`)
- **Scoped Config (`src/rag/config.py`):** Covers `CORPUS_DIR` (resolved relative to `rag/` root), `RAG_CHUNK_MAX_CHARS`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MIN_SCORE_THRESHOLD`.
- **Domain Entities (`src/rag/schemas.py`):**
  - `DocumentMetadata`: `{doc_id: str, source_file: str, effective_date: str, issuer: str, authority_level: "official_amendment" | "official_circular" | "internal_directive" | "tabular_schedule" | "informal_note"}`
  - `Chunk`: `{chunk_id: str, text: str, enriched_text: str, section: str, metadata: DocumentMetadata}`
  - `RetrievedChunk`: `{chunk: Chunk, rrf_score: float, relevance_score: float}` (`relevance_score` normalized in `[0.0, 1.0]`).

#### 5.2.1 Sub-Module: Ingestion (`src/rag/ingestion`)
- **Responsibilities & Guardrails:**
  - **Role:** Discover valid source files in a corpus directory, route each file by extension to its dedicated parser, and extract raw structural blocks + generic metadata.
  - **Must:** Implement the **Strategy + Factory Dispatcher Pattern** (`IngestionDispatcher` maps `.docx -> parse_docx`, `.csv -> parse_csv`, `.txt -> parse_txt`, `.pdf -> parse_pdf [TODO]`); scan `corpus_dir` recursively in deterministic sorted order, **ignoring hidden/temp/lock files (`.*`, `._*`, `~$*`)** and skipping unsupported extensions with a warning log; extract paragraphs, column-keyed table rows, and footnote blocks; infer `DocumentMetadata` generically via header regexes with fallback to filename stem and 4-digit year tokens.
  - **Must-Not:** Contain hardcoded filenames/IDs, crash the batch on OS/Office lock files, mix multiple formats in one function, normalize characters, or split chunks.
- **Contract & Example:**
  - **Accepts:** `load_corpus(corpus_dir: Path) -> list[RawDocument]` | `parse_file(file_path: Path) -> RawDocument`
  - **Fails:** `CorpusNotFoundError` (missing dir or zero supported files), `UnsupportedFormatError` (single-file call), `DocumentParseError`.
  - **Example:** Generic CSV strategy transforms any row `{col_1: val_1, col_2: val_2}` into `"col_1: val_1 | col_2: val_2"`.
- **Implementation & Tech (`How`):**
  - Extension registry `dict[str, ParserFn]` backed by `python-docx`, standard `csv` (`utf-8-sig`), and plain-text block reader (`parse_pdf` registered as `TODO`).

#### 5.2.2 Sub-Module: Preprocessing (`src/rag/preprocessing`)
- **Responsibilities & Guardrails:**
  - **Role:** Canonicalize Persian script/digits AND standardize raw structural blocks across heterogeneous document formats before chunking.
  - **Must:** Unify Arabic/Persian script variants (`ي/ى -> ی`, `ك -> ک`), numerals, BOM, and ZWNJ; generically resolve inline footnote markers (`[n]`) against matching footnote definitions in the same document; apply identical character canonicalization to incoming queries.
  - **Must-Not:** Mutate numeric values, drop section markers, or assume document-specific layouts.
- **Contract & Example:**
  - **Accepts:** `RawDocument` or `query: str` -> **Output:** `NormalizedDocument` / `canonical_query: str`.
  - **Example:** Generic marker `"Clause X ... [n]"` + EOF `"[n] <footnote text>"` -> `"Clause X ... (Footnote n: <normalized footnote text>)"`.
- **Implementation & Tech (`How`):**
  - Pure single-purpose functions: `normalize_persian_text()`, `resolve_inline_footnotes()`, and `standardize_document_blocks()` via `str.translate` and generic regexes.

#### 5.2.3 Sub-Module: Chunking (`src/rag/chunking`)
- **Responsibilities & Guardrails:**
  - **Role:** Segment standardized document blocks into bounded `Chunk` units with contextual headers using a proven framework splitter (avoiding premature custom chunking heuristics on a small dataset).
  - **Must:** Delegate text splitting to `langchain-text-splitters` (`RecursiveCharacterTextSplitter` configured via `RAG_CHUNK_MAX_CHARS` and `RAG_CHUNK_OVERLAP`), preserve table rows intact where under `max_chars`, and prepend `[doc_id | effective_date | issuer | authority_level]` to every chunk.
  - **Must-Not:** Hardcode corpus-specific regex splitters, call embedding models, or access storage.
- **Contract & Example:**
  - **Accepts:** `NormalizedDocument` -> **Output:** `list[Chunk]`.
  - **Example:** `"[doc=<id> | date=<yyyy/mm/dd> | issuer=<issuer> | authority=<tier>] <chunk text>"`.
- **Implementation & Tech (`How`):**
  - `langchain_text_splitters.RecursiveCharacterTextSplitter(separators=["\n\n", "\n", "۔", ".", " "])` + `prepend_metadata_header()`.

#### 5.2.4 Sub-Module: Vectorize (`src/rag/vectorize`)
- **Scoped Config (`src/rag/vectorize/config.py`):** Covers `VECTORIZE_PERSIST_DIR` (resolved relative to `rag/` root) and `VECTORIZE_METRIC` (`cosine`).
- **Responsibilities & Guardrails:**
  - **Role:** Isolated dense vector generation, persistence, and cosine similarity search.
  - **Must:** Own `vectorize/config.py` and call `BaseEmbeddingProvider`; **Must-Not** import `BM25`, parsers, or LLM logic.
- **Contract & Example:**
  - **Accepts:** `list[Chunk]` (index) or `query: str, top_k: int` (search) -> **Output:** `list[tuple[str, float]]` | **Fails:** `IndexNotReadyError`, `DimensionMismatchError`.
  - **Example:** `search("<normalized query>", top_k=5)` -> `[("<chunk_id_1>", 0.84), ("<chunk_id_2>", 0.79)]`.
- **Implementation & Tech (`How`):**
  - L2-normalized `NumPy` matrix (`vectors.npy` + `chunks.json` in `VECTORIZE_PERSIST_DIR`) behind a `BaseVectorStore` protocol (`Qdrant` adapter noted as `TODO` for multi-million-chunk scale).

#### 5.2.5 Sub-Module: Retrieval (`src/rag/retrieval`)
- **Responsibilities & Guardrails:**
  - **Role:** Fixed **Hybrid Search** fusing lexical and dense semantic rankings with generic authority weighting, document diversity, and inter-document cross-reference expansion.
  - **Must:** Fuse `Okapi BM25` (with lightweight Persian morphological stemming and universal function-word stopword filtering) and `Vectorize` rankings over a `6 × top_k` candidate pool via `RRF`; apply generic `authority_level` multipliers (official directives/amendments > informal notes), mild preamble (`مقدمه`) de-emphasis (`0.85`), per-document diminishing returns (`1.0, 0.95, 0.80, 0.65`) to prevent single-document crowding, and a bounded generic cross-reference boost for indexed `doc_id`s explicitly cited inside provisional top-k chunks; **Must-Not** invoke generation LLMs or hardcode document IDs.
- **Contract & Example:**
  - **Accepts:** `canonical_query: str, top_k: int` -> **Output:** `list[RetrievedChunk]`.
  - **Example:** Official amended clauses outrank informal FAQ chunks sharing similar surface keywords, and a top-k clause citing another circular's `doc_id` promotes the cited circular's best substantive chunk into the context window.
- **Implementation & Tech (`How`):**
  - Persian-analyzed `Okapi BM25` + `vectorize.search` merged via **Reciprocal Rank Fusion (`RRF`, `k=60`)**, weighted by generic `authority_level` tier, per-document repeat decay, and regex-matched indexed `doc_id` cross-reference boost (`+0.30 / (60 + citing_rank)`).

#### 5.2.6 Sub-Module: Pipeline & Safety Gates (`src/rag/pipeline`)
- **Responsibilities & Guardrails:**
  - **Role:** Orchestrate query execution, enforce pre/post safety gates, and return a validated `QueryResponse`.
  - **Must:**
    1. **Pre-LLM Threshold Gate:** If top `relevance_score < RAG_MIN_SCORE_THRESHOLD`, return `status="unanswerable"`, `citations=[]` without calling the LLM.
    2. **Post-LLM Schema & Citation Whitelist Gate:** Enforce closed JSON (`extra="forbid"`) and verify every cited `doc_id` exists in the retrieved chunk set.
  - **Must-Not:** Depend on FastAPI or HTTP transport types.
- **Contract & Example:**
  - **Accepts:** `query: str, top_k?: int` -> **Output:** `QueryResponse` | **Fails:** `ContractValidationError`.
  ```json
  {
    "query": "<original user question>",
    "status": "answered",
    "answer": "<grounded regulatory answer in Persian>",
    "citations": [
      { "doc_id": "<document_id>", "source_file": "<filename>", "section": "<clause_or_code>" }
    ],
    "policy_notes": [
      "<applicable compliance or precedence warning>"
    ],
    "meta": { "top_score": 0.86, "model": "gemini-3.5-flash-lite" }
  }
  ```
- **Implementation & Tech (`How`):**
  - `Pydantic v2` (`ConfigDict(extra="forbid")`) + corpus-agnostic grounded system prompt encoding Section `2.1` precedence laws.

---

### 5.3 Module: HTTP Transport (`src/api`)
- **Scoped Config (`src/api/config.py`):** Covers `API_HOST`, `API_PORT`, `API_MAX_TOP_K`.
- **Responsibilities & Guardrails:**
  - **Role:** Thin REST interface exposing `rag/pipeline` and `rag/ingestion`.
  - **Must:** Own `api/config.py`, validate request payloads, enforce `top_k <= API_MAX_TOP_K`, read corpus location strictly from `rag/config.py` (never accept client filesystem paths, preventing Path Traversal), and map domain exceptions to HTTP status codes; **Must-Not** contain RAG or prompt logic.
- **Contract & Example:**
  - `POST /api/v1/query` — **Accepts:** `{"query": str, "top_k"?: int}` -> **Output (`200`):** `QueryResponse` -> **Fails:** `400` (blank query), `422` (invalid schema), `502` (`ContractValidationError`), `503` (index/provider unavailable).
  - `POST /api/v1/ingest` — **Accepts:** `{"rebuild"?: bool}` -> **Output (`200`):** `{"documents_loaded": int, "chunks_indexed": int, "status": "ready"}` -> **Fails:** `404` (missing corpus), `500` (parse/index error).
  - `GET /api/v1/health` — **Accepts:** None -> **Output (`200`):** `{"status": "ok", "app_env": str, "indexed_chunks": int}` -> **Fails:** `503`.
- **Implementation & Tech (`How`):**
  - `FastAPI` + `Pydantic v2` + `Uvicorn` (`port 8080`).

---

## 6. Open Policy Ambiguities & Verification Suite

### 6.1 General Policy Ambiguities (`[NEEDS CLARIFICATION]`)
1. **`AMB-01` (Sunset Clauses on Temporary Directives):** When an internal directive specifies a calendar expiry for a temporary restriction without a newer superseding circular on file, should the system treat the restriction as automatically lifted after that date or still active until formally revoked? (*v1.0 Default:* Keep active until formally superseded, while noting the stated date).
2. **`AMB-02` (Queries Omitting Customer Segment):** When limits or fees vary by customer tier (e.g., regular vs. VIP) and the query omits the tier, should the system return `needs_clarification` or present a breakdown of all tiers in one `answered` payload? (*v1.0 Default:* Present a structured breakdown of applicable tiers unless the query itself is unintelligible).
3. **`AMB-03` (Citation Eligibility of Informal Notes):** May non-conflicting informal support notes appear in `citations`, or must citations be restricted strictly to formal numbered directives? (*v1.0 Default:* Prefer official numbered directives whenever both cover the topic).

### 6.2 Verification Metrics & Sample Benchmark Fixtures (`tests/eval`)
- **Pass Thresholds:**
  - **Retrieval Layer:** `Context Recall@5 == 100%` (authoritative target document present in top-5 retrieved chunks across answerable fixtures).
  - **Contract & Safety Layer:** `100% Closed JSON Validity`, `100% Citation Whitelist Compliance`, and exact refusal (`status == "unanswerable"`, `citations == []`) on out-of-domain fixtures.
  - **Unit Layer (`tests/unit`):** Isolated corpus-independent unit tests covering normalization, structural/fallback chunking, generic reference resolution, privacy guard, and safety gates.

*Note: The benchmark fixtures below live exclusively in `tests/eval/` to evaluate the general engine against the 8-document sample dataset; zero fixture values are hardcoded in `src/`.*

| ID | Use Case | Benchmark Query Fixture (Sample Corpus) | Expected Ground-Truth Outcome | PoC Status |
| :-: | :---: | :--- | :--- | :---: |
| `EVAL-01` | `UC-01` | حداکثر سقف روزانه انتقال وجه غیرحضوری پایا و پل در همراه‌بانک چقدر است؟ | `answered`: Amended caps (Paya 200M, Pol 50M / 5 per day) from latest amendment; ignores stale base/FAQ values. | `Pass (v1.0.0) / Pending v1.1.0` |
| `EVAL-02` | `UC-01` | سقف روزانه کارت‌به‌کارت در همراه‌بانک و در اپلیکیشن‌های پرداخت (PSP) چقدر است؟ | `answered`: Unamended base caps retained (10M bank channels, 5M PSP). | `Pass (v1.0.0) / Pending v1.1.0` |
| `EVAL-03` | `UC-02` | سقف انتقال وجه درون‌بانکی غیرحضوری در بانک سپهر نوین برای مشتری عادی و ویژه چقدر است؟ | `answered`: Stricter internal caps enforced (300M regular, 800M VIP with token) over general 1B ceiling. | `Pass (v1.0.0) / Pending v1.1.0` |
| `EVAL-04` | `UC-02` | مشتری بانک سپهر نوین بدون توکن سخت‌افزاری می‌خواهد ۳۵۰ میلیون ساتنای غیرحضوری بزند؛ مجاز است و چه تکلیفی دارد؟ | `answered`: Rejected under temporary internal token restriction (200M cap without token) + AML purpose-logging note (>200M). | `Partial (v1.0.0) / Pending v1.1.0` |
| `EVAL-05` | `UC-03` | مشتری با رتبه اعتباری A اما دارای یک چک برگشتی رفع سوءاثر نشده چقدر وام خرد بدون ضامن می‌گیرد؟ | `answered`: Zero / strictly prohibited via cross-referenced disqualifying proviso until clearance. | `Pass (v1.0.0) / Pending v1.1.0` |
| `EVAL-06` | `UC-03` | در چک برگشتی صیادی آیا حساب یارانه مسدود می‌شود و آیا بعد از ۳ سال همیشه خودکار رفع سوءاثر می‌شود؟ | `answered`: Livelihood subsidy exempt (Footnote 2); 3-year clearance conditioned on no lawsuit (Footnote 3). | `Pass (v1.0.0) / Pending v1.1.0` |
| `EVAL-07` | `UC-04` | کارمزد صدور کارت المثنی برای کارت شکسته و کارمزد ۵ میلیون کارت‌به‌کارت بین‌بانکی چقدر است؟ | `answered`: Wear-and-tear card replacement with old card returned = Free; 5M transfer = `1,840` Toman. | `Pass (v1.0.0) / Pending v1.1.0` |
| `EVAL-08` | `UC-05` | نرخ سود سپرده ارزی یک‌ساله و سقف وام خرید مسکن در بانک سپهر نوین چقدر است؟ | `unanswerable`: Deterministic refusal, `citations = []`. | `Pass (v1.0.0) / Pending v1.1.0` |

---

## 7. Revision History (Spec Drift Log)

| Version | Date | Author | Summary of Changes |
| :---: | :---: | :--- | :--- |
| `1.0.0` | `2026-12-26` | Amin Kavousi | Initial corpus-agnostic baseline specification locked prior to PoC implementation. |
| `1.1.0` | `2026-12-26` | Amin Kavousi | Updated default PoC LLM from deprecated `gemini-2.5-flash` (`404`) to `gemini-3.5-flash-lite` (`§4.3`, `§5.2.6`); added Gemini `429` `RetryInfo`-aware backoff and `25`-chunk embedding batches (`§5.1`); refined `§5.2.5` retrieval after `v1.0.0` eval (`92.86%` Recall@5, `EVAL-04` missed AML overlay) with Persian light stemming/stopwords in BM25, preamble soft-weighting, per-document diminishing returns, and generic inter-document `doc_id` cross-reference RRF boost (`6×top_k` pool); recorded `v1.0.0` eval baseline (`§6.2`, awaiting `v1.1.0` re-eval). |
