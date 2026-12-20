# Changelog

## 2.0.0
- **Multi-worker by design:** Redis for rate limits / answer cache / quotas / arq queue, Chroma server, startup guards that refuse unsafe `API_WORKERS > 1`.
- **Compliance:** content-hash idempotent ingestion; saga-style `delete_document` (vectors, BM25, tables, cache, shares, upload, audit redaction, retries); user erasure.
- **Zero silent failures:** JSON-lines logging with `rid=`, per-stage latency, rerank score stats/shift, token + cost metering per user, graceful degradation (quoted passages + warnings), admin LLM test, real `/ready`.
- **Security:** RBAC `allowed_doc_ids` inside Chroma filters (+ read shares), anti-injection delimiters, per-user token quotas, admin-only audit with queries/answers/doc ids/refusals.
- **Parsing:** PyMuPDF4LLM layout parser (Markdown tables), PPTX/HTML loaders, XLSX cell ranges, automatic OCR below 50 chars, header/footer removal at ≥ 60 %, element-aware token chunking, optional Gemini Vision.
- **Retrieval/agent:** Gemini / BGE-M3 embeddings, metadata pre-filters (doc, page, element, date), `RERANK_CANDIDATES=15`, ONNX option, query-understanding node (acronyms, multi-hop), groundedness verifier, **year-coverage refusal** (fixes "FY2022" answered from FY2023-25 pages).
- **Evaluation:** golden-set schema/generator, Recall@k + MRR, RAGAS-gated `evaluate.py`, per-collection calibration stored in Chroma metadata.
- **Delivery:** production Dockerfile + compose (API workers, Chroma, Redis, arq worker, UI), CI (ruff, mypy, pytest, gitleaks, pip-audit, eval regression, real-model job), pre-commit, Locust load test, pinned requirements.
- Fixed: first indexed batch could be skipped when a user's keyword table was created; analytics answering questions about other documents (anchoring); "How many…" prose questions misread as row counts.


## 1.2.0
- **Multi-worker ready:** persistent SQLite-FTS5 keyword index (replaces the in-memory BM25), cache versions, login lock-out and job heartbeats stored in SQLite; optional Chroma *server* mode (`VECTOR_BACKEND=chroma_http`); the app refuses `API_WORKERS>1` with embedded Chroma.
- **Enterprise controls:** admin/user roles (first account = admin, `ADMIN_USERNAME`), account disable, full-erasure delete, audit log, admin stats; change-password that revokes old tokens; DB-level duplicate-upload guard.
- **Complex table questions:** with an LLM available, SQL is generated and run in a read-only, tenant-scoped, time/row-limited sandbox (attack-tested).
- **Answers without Ollama:** optional in-process local LLM (`LLM_PROVIDER=local`).
- **Calibration:** `scripts/calibrate.py` recommends `RERANK_MIN_SCORE` from your own documents.
- Streamlit admin/account panels, headless UI smoke tests, Dependabot, pip-audit, SECURITY/CONTRIBUTING.
- Fixed: first indexed batch could be skipped when a user's keyword table was created.

## 1.1.0
- Exact table analytics: sum / average / min / max / count, group-by, filters and top-N over CSV/XLSX via SQLite (no LLM needed).
- Optional OCR for scanned PDFs (Tesseract).
- API hardening: request IDs, access log, security headers, `/ready` probe.
- Docker: non-root user, health checks, optional Tesseract build arg.
- GitHub Actions CI (lint, tests on Python 3.10-3.12, real-model tests, Docker build); integration tests for real ChromaDB / LangGraph / MLflow / MiniLM / cross-encoder.
- Fixed: "how many ..." prose questions could be mistaken for table row counts.

## 1.0.0
- Initial release: hybrid BM25 + vector retrieval, cross-encoder re-ranking, LangGraph agent with memory, FastAPI + OAuth2/JWT, Streamlit UI, MLflow tracking.
