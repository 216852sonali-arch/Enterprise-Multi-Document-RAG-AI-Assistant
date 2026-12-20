# How it works

See the Mermaid diagram in the README. This page explains each stage and *why* it exists.

## Ingestion (arq worker, or a thread in dev)
1. **Upload** (API): streamed to disk in 1 MiB blocks, size/type checked, SHA-256 computed. The partial unique index
   `(owner, sha256)` on active documents makes upload **idempotent** even across workers (duplicates return the existing document).
2. **Queue**: `INGEST_MODE=queue` enqueues an arq job in Redis; the document row (`queued → processing → ready | failed`, `attempts`, `progress`) is the job status
   (`GET /documents/{id}/job`, `POST /documents/{id}/retry`). Failed jobs keep the upload for retries; a worker that dies is detected by a heartbeat and the job is failed (never stuck).
3. **Parse** (`ingestion/parsers.py`, `layout.py`): PyMuPDF4LLM Markdown per page (tables intact) with pypdf fallback; pages with < 50 characters are OCRed (Tesseract) and tagged `ocr_used`;
   recurring header/footer lines (≥ 60 % of sampled pages) are removed; optional Gemini Vision describes figures / table images (`vision_used`); DOCX/PPTX/HTML/XLSX/CSV loaders keep sheet, cell range, slide, heading metadata.
4. **Chunk** (`chunking.py`): prose 400–600 tokens (≈ 4 chars/token) with 15 % overlap, tables whole (split by rows with the header repeated only above `TABLE_MAX_CHARS`), figures with captions.
   Every chunk carries `doc_id, page, page_end, section, element_type, ocr_used, vision_used, sheet, cell_range, doc_day`.
5. **Embed + index**: `gemini-embedding-001` (or BGE-M3 / MiniLM) → Chroma; the same text → SQLite FTS5 (BM25); CSV/XLSX rows also → a SQL table. Re-running a job first purges partial output, so retries never duplicate.

## Question answering (LangGraph)
| node | what it does |
|---|---|
| `load_memory` | last N turns of the session (SQLite) |
| `understand_query` | follow-up → standalone query; **acronym expansion** (glossary); `page N` → metadata filter; heuristic + LLM **multi-hop decomposition**; answer-cache lookup keyed by *(query, allowed_doc_ids, collection versions, rerank threshold)* |
| `retrieve` | per sub-query: Chroma query **pre-filtered** by `doc_id ∈ allowed_doc_ids` (+ page / element / date) ∥ FTS5 BM25 per owner → RRF → cross-encoder (15 candidates, optional ONNX); logs score distribution and rank shift; table questions get an exact SQL result |
| `grade` | calibrated per-collection threshold; **year coverage** (asking for FY2022 when no passage mentions 2022 ⇒ refuse and say what *is* covered); lexical evidence check if the reranker is down; one retry with a reformulated query |
| `generate` | passages fenced in `<<<CTX-nonce …>>>` markers, quota check, usage + cost metering; any upstream failure ⇒ quoted passages + warning |
| `verify` | every claim must be supported by the passages it cites (words **and** numbers/number-words); otherwise regenerate once → trim unsupported sentences → refuse |
| `save_memory` | chat history + an **audit row** (question, answer, doc ids, refused flag, rid) |

Streaming sends `token` events as they arrive; if verification changes the answer a `replace` event carries the corrected text.

## Compliance deletion
`DocumentLifecycle.delete_document` → status `deleting` (instantly invisible: scopes only contain `ready` documents) → purge vectors, BM25 entries, tables, cached answers, shares,
upload, redact audit → row removed. Any failed step is retried by the housekeeping loop until the purge is complete.

## Observability
`LOG_JSON=true` prints one JSON object per line with `rid` (request id, also returned as `X-Request-ID`): `http`, `node`, `retrieval` (timings, rerank min/p50/max, `top1_changed`, `rank_shift_mean`),
`llm_call` (model, input/output tokens, cost, ms), `verify`, `llm_error`, `quota_exceeded`, `injection_suspected`, `delete_step_failed`. MLflow gets the same numbers as step metrics.
`/health` = process alive; `/ready` = database + Chroma + Redis reachable (503 otherwise), Gemini trouble only marks `degraded`.
