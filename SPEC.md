---
spec_id: SPEC-001
title: Banking Regulatory Compliance Assistant
version: 1.0.0
status: Pre-Implementation Baseline
methodology: Spec-Anchored SDD
author: Amin Kavousi
last_updated: 2026-12-26
---

# Banking Regulatory Compliance Assistant

## 1. Overview & Scope
A modular, configuration-driven regulatory compliance system for bank branch officers and operational support staff. It ingests heterogeneous banking regulations—Central Bank circulars, amendments, internal bank directives, fee schedules, cheque rules, and AML policies—and serves deterministic, citation-grounded answers via a standalone Python engine and REST API.

- **In-Scope:**
  - Single-turn Persian regulatory Q&A over `.docx` (text + tables), `.csv`, and `.txt` (with footnotes and Arabic/Persian script variants).
  - Deterministic conflict resolution across document dates and authority levels, plus mandatory compliance warnings.
  - Pre-generation relevance thresholding, closed-schema JSON output, and explicit refusal (`unanswerable`) for out-of-corpus queries.
- **Out-of-Scope:**
  - Core-banking integration, live customer credit/cheque lookups, or transaction execution.
  - Frontend UI, authentication/session management, multi-turn chat memory, or scanned-image OCR.

---

## 2. Domain Rules & Behavioral Guardrails

### 2.1 Regulatory Precedence Order
Conflicting rules across documents resolve strictly in this priority order:
1. **Mandatory AML Overlay:** AML obligations (`۰۳/۱۸۹۰۴۵`: purpose logging >200M, deal proof >500M, cash proof >15M) apply unconditionally on top of all transfer caps.
2. **Stricter Internal Bank Policy:** Internal directives (`د-۴۰۵/۸۸`, *Sepehr Novin Bank*) override general Central Bank ceilings whenever imposing a stricter cap or temporary restriction.
3. **Temporal Partial Supersession:** Newer amendments (`۰۵/۲۱۸۴۵۰`, 1405) supersede only explicitly modified clauses of base circulars (`۰۳/۱۴۲۸۹۰`, 1403); unmodified base clauses remain active.
4. **Formal over Informal Authority:** Numbered official circulars and fee schedules always override informal support notes (`FAQ 1404`).

### 2.2 Behavioral Guardrails
- **ALWAYS** derive every figure and rule strictly from retrieved corpus chunks and cite exact `doc_id` + `section`.
- **ALWAYS** apply qualifying provisos (*tabsareh*) and footnotes bound to tables or articles before stating eligibility.
- **CLARIFY / WARN** separate answers by customer tier/channel (or return `needs_clarification` if ambiguous) and attach AML overlays in `policy_notes`.
- **NEVER** guess, extrapolate silent rules, use pre-trained general knowledge, or transmit internal directives (`د-*`) to external endpoints when `APP_ENV=on_premise`.

---

## 3. Core Use Cases

- **`UC-01` (Amended vs. Base Caps):** **GIVEN** Base `۰۳/۱۴۲۸۹۰` (1403), Amendment `۰۵/۲۱۸۴۵۰` (1405), and `FAQ` (1404), **WHEN** queried on non-branch `Paya`/`Pol` vs. `Card-to-Card` caps, **THEN** return 1405 caps for `Paya` (200M) and `Pol` (50M, max 5/day) citing `۰۵/۲۱۸۴۵۰`, ignore stale 1404 FAQ figures, and return unamended 1403 `Card-to-Card` caps (10M bank / 5M PSP) citing `۰۳/۱۴۲۸۹۰`.
- **`UC-02` (Internal Bank Caps & AML):** **GIVEN** Central Bank 1B intra-bank and 500M non-branch `Satna` caps, **WHEN** queried for *Sepehr Novin Bank* intra-bank caps or a 350M non-branch `Satna` without a hardware token, **THEN** enforce `د-۴۰۵/۸۸` (intra-bank: 300M regular / 800M VIP with token; `Satna` >200M restricted to hardware tokens through Dey 1405) and attach AML purpose-logging warning >200M (`۰۳/۱۸۹۰۴۵`).
- **`UC-03` (Tables, Provisos & Footnotes):** **GIVEN** Micro-loan table Art. 4 + Art. 9 Note 2 (`۰۴/۰۹۱۲۳۴`) and Sayad cheque rules + EOF footnotes `[1]–[3]` (`04/112098`), **WHEN** queried on a Grade-A applicant with an uncleared bounced cheque, subsidy-account freezing, or 3-year clearance, **THEN** enforce disqualifying rules (0 loan eligibility; livelihood subsidy accounts exempt per Footnote 2; 3-year clearance requires no active lawsuit per Footnote 3).
- **`UC-04` (Fee Formulas & Exceptions):** **GIVEN** 1405 Fee Schedule (`FEE-01..09`) and VIP rules (`د-۴۰۵/۸۸`), **WHEN** queried on damaged-card replacement or transfer fees, **THEN** apply exact formula, min/max bounds, and exception clauses (0 fee for wear-and-tear card replacement upon returning old card under `FEE-07`).
- **`UC-05` (Out-of-Domain Refusal):** **GIVEN** a query outside the corpus (e.g., FX deposit rates or housing mortgages), **WHEN** queried, **THEN** filter via relevance threshold or refuse deterministically (`status = "unanswerable"`, `citations = []`).
- **`UC-06` (Underspecified Context):** **GIVEN** a query whose answer varies by missing parameters, **WHEN** queried, **THEN** explicitly enumerate valid tiers or return `status = "needs_clarification"`, ensuring every `answered` response carries `>= 1` verified citation.

---

## 4. Architecture, Tech Stack & Code Standards

### 4.1 Runtime Stack & Engineering Best Practices
- **Core Stack:** `Python 3.12+` (strict type annotations), `FastAPI` + `Pydantic v2` (`API` & contracts), `NumPy` (`Vectorize` cosine store), `python-docx` / standard `csv` (`Ingestion`), `httpx` / `google-genai` (`Models`).
- **Clean Code & Design Principles:**
  - **SRP (Single Responsibility):** Every module, class, and function covers **one single domain operation** (no multi-purpose god-functions mixing parsing, normalization, and indexing).
  - **DRY (Don't Repeat Yourself):** Shared schemas, text canonicalization, and config loaders exist once at their owning boundary.
  - **KISS & YAGNI:** Zero speculative feature flags, unused mode switches, or dead abstractions. Unimplemented enterprise adapters (e.g., air-gapped `vLLM` or `.pdf` parser) are explicitly marked with architectural `TODO` stubs to keep the PoC lean and maintainable over years.
  - **Unidirectional Dependencies & Scoped Configs:** Imports flow strictly `api -> rag -> models`. A single root `.env` hydrates colocated `config.py` files inside each module.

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
│   │   ├── preprocessing/           # Script/numeral canonicalization + structural block standardization
│   │   ├── chunking/                # Structural legal splitter with paragraph fallback + metadata header
│   │   ├── vectorize/               # Isolated sub-module: config.py, service.py, numpy_store.py
│   │   ├── retrieval/               # Fixed Hybrid Search: Okapi BM25 + Dense Vector fused via RRF
│   │   └── pipeline/                # Score threshold gate -> grounded generation -> citation whitelist gate
│   └── api/                         # Thin FastAPI transport: config.py, app.py, routes.py
└── tests/
    ├── unit/                        # Isolated unit tests (normalization, chunking, guards, contracts)
    └── eval/                        # Golden 8-case evaluation runner & Baseline vs. Hybrid comparison
```

### 4.3 Root `.env` Contract & Deployment Topology (`PoC` vs. `On-Premise`)

```ini
APP_ENV=poc_cloud                          # "poc_cloud" | "on_premise" (blocks cloud adapters when on_premise)
API_HOST=0.0.0.0
API_PORT=8080

MODEL_PROVIDER=gemini                      # "gemini" (active PoC) | "local_onprem" (architectural TODO stub)
GEMINI_API_KEY=your_api_key_here
LLM_MODEL_NAME=gemini-2.5-flash
LLM_TEMPERATURE=0.0
EMBEDDING_MODEL_NAME=gemini-embedding-001

CORPUS_DIR=../materials
VECTORIZE_PERSIST_DIR=./data/index
RAG_CHUNK_MAX_CHARS=700
RAG_CHUNK_OVERLAP=80
RAG_TOP_K=5
RAG_MIN_SCORE_THRESHOLD=0.20               # Normalized [0..1] relevance floor before calling LLM
```

| Dimension | Laptop `PoC` (`APP_ENV=poc_cloud`) | Bank Production (`APP_ENV=on_premise`) |
| :--- | :--- | :--- |
| **Models (`src/models`)** | `Gemini` adapter (`gemini-2.5-flash` + `gemini-embedding-001`) over simulated corpus. | Self-hosted `vLLM` (`Qwen2.5-14B/32B`) + local `BAAI/bge-m3` (+ GPU Cross-Encoder reranker). |
| **Storage & Security** | Local `NumPy` persisted store (`./data/index`); zero real customer data. | Air-gapped `Qdrant/pgvector`, egress blocked by privacy guard, RBAC & immutable audit logs. |

### 4.4 Environment Setup & Executable Commands
All commands run from `rag/` inside an isolated Python `3.12+` virtual environment (`.venv/`, git-ignored):
- **Setup Venv & Install:** `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- **Ingest Corpus (CLI):** `PYTHONPATH=src .venv/bin/python -m rag.pipeline.cli --ingest`
- **Run API Server:** `PYTHONPATH=src .venv/bin/uvicorn api.app:app --host 0.0.0.0 --port 8080`
- **Run Unit Tests:** `PYTHONPATH=src .venv/bin/pytest tests/unit -q`
- **Run Golden Eval Suite:** `PYTHONPATH=src .venv/bin/python -m tests.eval.run_eval`

---

## 5. Module Specifications

Each module follows: **Responsibilities & Guardrails** -> **Contract & Example** -> **Implementation & Tech (`How`)**.

---

### 5.1 Module: Model Providers (`src/models`)
- **Responsibilities & Guardrails:**
  - **Role:** Unified LLM and Embedding gateway using the **Adapter + Factory Pattern**.
  - **Must:** Own `models/config.py`; expose only `BaseLLMProvider` and `BaseEmbeddingProvider`; provide a working `Gemini` adapter for PoC and clean `TODO` interface stubs for `LocalOnPrem` (`vLLM`/`Ollama`) to demonstrate zero-code swappability.
  - **Must-Not:** Import from `rag/` or `api/`; leak vendor SDK types; allow cloud providers when `APP_ENV=on_premise`.
- **Contract & Example:**
  - **Interface:** `generate_json(system: str, prompt: str, schema: type) -> dict` | `embed(texts: list[str]) -> list[list[float]]`
  - **Fails:** `PrivacyViolationError` (`on_premise` + cloud provider), `ProviderError`, `NotImplementedError` (when invoking an unimplemented `TODO` stub).
  - **Example:** Switching `MODEL_PROVIDER=gemini` -> `local_onprem` routes through `factory.py` without touching `src/rag`.
- **Implementation & Tech (`How`):**
  - Python `Protocol`/`ABC`; `Gemini` REST/SDK client (`temperature = 0.0`, native JSON response schema); `local_stub.py` documenting the exact `vLLM/BGE-M3` on-premise production contract via `TODO`.

---

### 5.2 Module: Core RAG Engine (`src/rag`)
- **Domain Entities (`src/rag/schemas.py`):**
  - `DocumentMetadata`: `{doc_id: str, source_file: str, effective_date: str, issuer: "central_bank" | "internal_bank", authority_level: "official_amendment" | "official_circular" | "internal_directive" | "informal_faq"}`
  - `Chunk`: `{chunk_id: str, text: str, enriched_text: str, section: str, metadata: DocumentMetadata}`
  - `RetrievedChunk`: `{chunk: Chunk, rrf_score: float, relevance_score: float}` (`relevance_score` normalized in `[0.0, 1.0]`).

#### 5.2.1 Sub-Module: Ingestion (`src/rag/ingestion`)
- **Responsibilities & Guardrails:**
  - **Role:** Route each source file to its dedicated format handler and extract raw blocks + `DocumentMetadata`.
  - **Must:** Implement the **Strategy + Factory Dispatcher Pattern** (`IngestionDispatcher` maps `.docx -> parse_docx`, `.csv -> parse_csv`, `.txt -> parse_txt`, `.pdf -> parse_pdf [TODO]`); extract paragraphs, header-labeled table rows, and EOF footnotes (`[1]..[n]`); resolve `doc_id` and `effective_date` from document header patterns (`شماره بخشنامه/ابلاغیه`, `تاریخ`) with deterministic fallback to filename tokens (e.g., `05_..._1405.csv` -> `doc_id="FEE-TABLE-1405"`, `effective_date="1405/01/01"`).
  - **Must-Not:** Put multiple file-format parsers inside one method, normalize characters, or split chunks.
- **Contract & Example:**
  - **Accepts:** `file_path: Path` -> **Output:** `RawDocument(source_file, raw_blocks, metadata)` | **Fails:** `UnsupportedFormatError`, `DocumentParseError`.
  - **Example:** `.csv` strategy turns `FEE-07` into `"کد خدمت: FEE-07 | خدمت: صدور کارت المثنی | کارمزد: ۲۵,۰۰۰ | ملاحظات: استهلاک طبیعی رایگان"`.
- **Implementation & Tech (`How`):**
  - Extension-keyed strategy registry dict (`dict[str, Callable[[Path], RawDocument]]`) backed by `python-docx` (paragraphs + tables), standard `csv` (`utf-8-sig`), and text/footnote reader (`parse_pdf` registered as an explicit `TODO` stub).

#### 5.2.2 Sub-Module: Preprocessing (`src/rag/preprocessing`)
- **Responsibilities & Guardrails:**
  - **Role:** Canonicalize Persian script/digits AND standardize heterogeneous raw blocks into clean, uniform sections before chunking.
  - **Must:** Unify `ي/ى -> ی`, `ك -> ک`, numerals, BOM/ZWNJ, and normalize structural markers (`ماده`, `تبصره`, `بند`, table records, inline footnotes) so downstream chunking receives consistent input; apply character normalization identically to user queries.
  - **Must-Not:** Drop legal clause numbers, amounts, or table column labels.
- **Contract & Example:**
  - **Accepts:** `RawDocument` or `query: str` -> **Output:** `NormalizedDocument` / `canonical_query: str`.
  - **Example:** `"ماده 4- ... [2]"` + EOF `"[2] مسدودي شامل يارانه معيشتي نمي شود"` -> `"ماده 4- ... (پاورقی 2: مسدودی شامل یارانه معیشتی نمی شود)"`.
- **Implementation & Tech (`How`):**
  - Single-purpose pure functions: `normalize_persian_chars()`, `bind_inline_references()`, and `standardize_blocks()` using `str.translate` and precompiled regexes.

#### 5.2.3 Sub-Module: Chunking (`src/rag/chunking`)
- **Responsibilities & Guardrails:**
  - **Role:** Segment standardized blocks into self-contained `Chunk` units with contextual headers.
  - **Must:** Split primarily on legal/structural units (`Article / Clause / Table Row / Q&A`), **automatically fall back** to paragraph/window splitting (`max_chars=700, overlap=80`) for unstructured prose, bind cross-referenced disqualifiers (Art. 9 Note 2 attached to Art. 4 table), and prepend `[doc_id | date | issuer | authority]`.
  - **Must-Not:** Call embedding models or storage layers.
- **Contract & Example:**
  - **Accepts:** `NormalizedDocument` -> **Output:** `list[Chunk]`.
  - **Example:** `"[doc=۰۵/۲۱۸۴۵۰ | date=1405/08/18 | issuer=central_bank | authority=official_amendment] بند ۱: سقف پایا غیرحضوری ۲۰۰,۰۰۰,۰۰۰ تومان..."`.
- **Implementation & Tech (`How`):**
  - Two clean functions: `split_structural_blocks()` + `fallback_window_split()`, followed by `inject_context_header()`.

#### 5.2.4 Sub-Module: Vectorize (`src/rag/vectorize`)
- **Responsibilities & Guardrails:**
  - **Role:** Isolated dense vector generation, persistence, and exact cosine search.
  - **Must:** Own `vectorize/config.py` and call `BaseEmbeddingProvider`; **Must-Not** import `BM25`, parsers, or LLM generation logic.
- **Contract & Example:**
  - **Accepts:** `list[Chunk]` (build) or `query: str, top_k: int` (query) -> **Output:** `list[tuple[str, float]]` | **Fails:** `IndexNotReadyError`, `DimensionMismatchError`.
  - **Example:** `search("کارت بانکی شکسته", top_k=2)` -> `[("05_csv#FEE-07", 0.84), ("07_faq#Q3", 0.79)]`.
- **Implementation & Tech (`How`):**
  - L2-normalized `NumPy` matrix (`vectors.npy` + `chunks.json` under `VECTORIZE_PERSIST_DIR`), behind a `VectorStore` interface (`Qdrant` swap noted as production `TODO`).

#### 5.2.5 Sub-Module: Retrieval (`src/rag/retrieval`)
- **Responsibilities & Guardrails:**
  - **Role:** Fixed **Hybrid Search** combining exact lexical matching with semantic vector similarity (no mode-switching bloat).
  - **Must:** Always fuse `BM25` and `Vectorize` rankings and apply authority/recency weighting (official circulars > informal `1404 FAQ`); **Must-Not** invoke generation LLMs.
- **Contract & Example:**
  - **Accepts:** `canonical_query: str, top_k: int` -> **Output:** `list[RetrievedChunk]` (sorted by fused score + raw similarity).
  - **Example:** `"سقف پایا همراه‌بانک"` ranks `۰۵/۲۱۸۴۵۰ (1405 Amendment)` above `۰۳/۱۴۲۸۹۰ (1403 Base)` and `1404 FAQ`.
- **Implementation & Tech (`How`):**
  - Okapi `BM25` + `vectorize.search` merged via **Reciprocal Rank Fusion (`RRF`, `k=60`)** multiplied by authority factor (`1.15` official circular vs. `0.85` informal FAQ).

#### 5.2.6 Sub-Module: Pipeline & Safety Gates (`src/rag/pipeline`)
- **Responsibilities & Guardrails:**
  - **Role:** Orchestrate query execution, enforce pre/post safety gates, and return a validated `QueryResponse`.
  - **Must:**
    1. **Pre-LLM Threshold Gate:** If top retrieval confidence `< RAG_MIN_SCORE_THRESHOLD`, short-circuit to `status="unanswerable"`, `citations=[]` without calling the LLM.
    2. **Post-LLM Schema & Citation Whitelist Gate:** Validate closed JSON (`extra="forbid"`) and verify every cited `doc_id` belongs to the retrieved context chunks.
  - **Must-Not:** Depend on FastAPI or HTTP objects.
- **Contract & Example:**
  - **Accepts:** `query: str, top_k?: int` -> **Output:** `QueryResponse` | **Fails:** `ContractValidationError`.
  ```json
  {
    "query": "سقف روزانه انتقال وجه غیرحضوری پایا چقدر است؟",
    "status": "answered",
    "answer": "سقف انتقال وجه غیرحضوری پایا ۲۰۰,۰۰۰,۰۰۰ تومان در روز به ازای هر کد ملی در هر بانک است.",
    "citations": [
      { "doc_id": "۰۵/۲۱۸۴۵۰", "source_file": "02_اصلاحیه_سقف_تراکنش_1405.docx", "section": "بند ۱" }
    ],
    "policy_notes": [
      "ثبت بابت دقیق تراکنش برای مبالغ بیش از ۲۰۰,۰۰۰,۰۰۰ تومان الزامی است (۰۳/۱۸۹۰۴۵ ماده ۲)."
    ],
    "meta": { "top_score": 0.86, "model": "gemini-2.5-flash" }
  }
  ```
- **Implementation & Tech (`How`):**
  - `Pydantic v2` (`ConfigDict(extra="forbid")`) + grounded prompt encoding Section `2.1` precedence rules.

---

### 5.3 Module: HTTP Transport (`src/api`)
- **Responsibilities & Guardrails:**
  - **Role:** Thin REST interface exposing `rag/pipeline` and `rag/ingestion`.
  - **Must:** Own `api/config.py`, validate request payloads, and map domain exceptions to HTTP status codes; **Must-Not** contain RAG or prompt logic.
- **Contract & Example:**
  - `POST /api/v1/query` — **Accepts:** `{"query": str, "top_k"?: int}` -> **Output (`200`):** `QueryResponse` -> **Fails:** `400` (blank query), `422` (invalid schema), `502` (`ContractValidationError`), `503` (index/provider unavailable).
  - `POST /api/v1/ingest` — **Accepts:** `{"rebuild"?: bool}` -> **Output (`200`):** `{"documents_loaded": 8, "chunks_indexed": int, "status": "ready"}` -> **Fails:** `404` (missing corpus), `500` (parse/index error).
  - `GET /api/v1/health` — **Accepts:** None -> **Output (`200`):** `{"status": "ok", "app_env": str, "indexed_chunks": int}` -> **Fails:** `503`.
- **Implementation & Tech (`How`):**
  - `FastAPI` + `Pydantic v2` + `Uvicorn` (`port 8080`).

---

## 6. Open Ambiguities & Golden Evaluation Suite

### 6.1 Domain Ambiguities (`[NEEDS CLARIFICATION]`)
1. **`AMB-01` (Satna Biometric Expiry — `د-۴۰۵/۸۸` Clause 3):** Temporary token-only restriction on 500M Satna runs "through end of Dey 1405". *v1.0 Assumption:* Enforce restriction unless a newer directive supersedes it.
2. **`AMB-02` (Unspecified Customer Tier):** Queries omitting Regular vs. VIP tier on intra-bank limits/fees. *v1.0 Assumption:* State both tiers explicitly in one `answered` response rather than blocking with `needs_clarification`.
3. **`AMB-03` (Informal FAQ Citation Eligibility — `07_FAQ`):** Whether still-accurate 1404 FAQ answers may appear in `citations`. *v1.0 Assumption:* Cite official numbered circulars/schedules whenever available.

### 6.2 Verification Metrics & Golden Evaluation Matrix (`tests/eval`)
- **Pass Thresholds:**
  - **Retrieval Layer:** `Context Recall@5 == 100%` (authoritative `doc_id` present in top-5 retrieved chunks for `EVAL-01..07`).
  - **Contract & Safety Layer:** `100% Closed JSON Validity`, `100% Citation Whitelist Compliance`, and exact refusal (`status == "unanswerable"`, `citations == []`) on `EVAL-08`.
  - **Unit Layer (`tests/unit`):** Isolated offline tests covering Persian canonicalization, structural/fallback chunking, privacy guard, and safety gates.

| ID | Use Case | Test Query (Persian) | Expected Outcome & Mandatory Citation | PoC Status |
| :-: | :---: | :--- | :--- | :---: |
| `EVAL-01` | `UC-01` | حداکثر سقف روزانه انتقال وجه غیرحضوری پایا و پل در همراه‌بانک چقدر است؟ | `answered`: Paya 200M, Pol 50M (max 5/day) — cites `۰۵/۲۱۸۴۵۰` (ignores 1403/1404 caps). | `Pending` |
| `EVAL-02` | `UC-01` | سقف روزانه کارت‌به‌کارت در همراه‌بانک و در اپلیکیشن‌های پرداخت (PSP) چقدر است؟ | `answered`: Bank channels 10M, PSP 5M — cites `۰۳/۱۴۲۸۹۰` & `۰۵/۲۱۸۴۵۰` Clause 4. | `Pending` |
| `EVAL-03` | `UC-02` | سقف انتقال وجه درون‌بانکی غیرحضوری در بانک سپهر نوین برای مشتری عادی و ویژه چقدر است؟ | `answered`: Regular 300M, VIP (with token) 800M — cites `د-۴۰۵/۸۸` Clause 2. | `Pending` |
| `EVAL-04` | `UC-02` | مشتری بانک سپهر نوین بدون توکن سخت‌افزاری می‌خواهد ۳۵۰ میلیون ساتنای غیرحضوری بزند؛ مجاز است و چه تکلیفی دارد؟ | `answered`: Not allowed (max 200M without hardware token per `د-۴۰۵/۸۸` Clause 3) + AML purpose note >200M (`۰۳/۱۸۹۰۴۵`). | `Pending` |
| `EVAL-05` | `UC-03` | مشتری با رتبه اعتباری A اما دارای یک چک برگشتی رفع سوءاثر نشده چقدر وام خرد بدون ضامن می‌گیرد؟ | `answered`: Zero / strictly prohibited until full clearance — cites `۰۴/۰۹۱۲۳۴` Art. 9 Note 2. | `Pending` |
| `EVAL-06` | `UC-03` | در چک برگشتی صیادی آیا حساب یارانه مسدود می‌شود و آیا بعد از ۳ سال همیشه خودکار رفع سوءاثر می‌شود؟ | `answered`: Subsidy account exempt (Footnote 2); 3-year clearance requires no lawsuit (Footnote 3) — cites `04/112098`. | `Pending` |
| `EVAL-07` | `UC-04` | کارمزد صدور کارت المثنی برای کارت شکسته و کارمزد ۵ میلیون کارت‌به‌کارت بین‌بانکی چقدر است؟ | `answered`: Damaged card with old card returned = Free (`FEE-07`); 5M card transfer = `1,840` Toman (`FEE-02`). | `Pending` |
| `EVAL-08` | `UC-05` | نرخ سود سپرده ارزی یک‌ساله و سقف وام خرید مسکن در بانک سپهر نوین چقدر است؟ | `unanswerable`: Explicit refusal, no guessing, `citations = []`. | `Pending` |

---

## 7. Revision History (Spec Drift Log)

| Version | Date | Author | Summary of Changes |
| :---: | :---: | :--- | :--- |
| `1.0.0` | `2026-12-26` | Amin Kavousi | Initial pre-implementation baseline specification locked prior to PoC coding. |
