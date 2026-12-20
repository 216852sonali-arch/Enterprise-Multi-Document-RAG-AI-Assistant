# Enterprise Multi-Document RAG Assistant


[![CI](https://github.com/216852sonali-arch/Enterprise-Multi-Document-RAG-AI-Assistant-/actions/workflows/ci.yml/badge.svg)](https://github.com/216852sonali-arch/Enterprise-Multi-Document-RAG-AI-Assistant-/actions)


FastAPI · LangGraph · ChromaDB · SQLite-FTS5 BM25 · Cross-Encoder reranking · Gemini · Redis · arq · Streamlit · MLflow

Upload PDF / DOCX / PPTX / XLSX / CSV / HTML / TXT, ask questions, get **cited, verified** answers — or an explicit
*"I could not find this"* when the documents don't contain it (including when you ask about a year the report doesn't cover).

## Architecture

```mermaid
flowchart LR
  UI[Streamlit UI] -->|JWT| API
  subgraph API["FastAPI × N workers"]
    AUTH[OAuth2 + JWT<br/>RBAC allowed_doc_ids] --> AGENT
    subgraph AGENT[LangGraph agent]
      direction LR
      M[load_memory] --> U[understand_query<br/>pronouns · acronyms · multi-hop · filters]
      U --> R[retrieve<br/>Chroma pre-filter + FTS5 BM25 → RRF → cross-encoder]
      R --> G{grade<br/>calibrated threshold<br/>+ year coverage}
      G -->|weak| X[expand_query] --> R
      G -->|ok| GEN[generate<br/>fenced context · quota · usage]
      GEN --> V[verify groundedness<br/>regenerate · trim · refuse]
      G -->|none| NA[refuse]
      V --> S[save memory + audit]
      NA --> S
    end
  end
  API -->|enqueue| Q[(Redis)]
  Q --> W[arq ingestion workers<br/>parse → OCR → chunk → embed → index]
  API <--> C[(Chroma server)]
  W --> C
  API & W <--> DB[(SQLite: users · docs · memory · audit · usage · FTS5 · tables)]
  API <--> Q
  AGENT -.->|LLM / embeddings / vision| GEM[Gemini API]
  API -.-> ML[MLflow]
```

| Concern | How it is handled |
|---|---|
| **Multi-worker** | Rate limits, answer cache, quotas and job queue live in **Redis**; vectors in a **Chroma server**; keyword index, versions, throttling in SQLite-WAL. `API_WORKERS > 1` without `REDIS_URL` + `VECTOR_BACKEND=chroma_http` ⇒ the app **refuses to start**. |
| **Lifecycle / GDPR-DPDP** | Content-hash (SHA-256) idempotent ingestion; `delete_document()` hides the doc instantly, then purges Chroma vectors, BM25 entries, SQL tables, cached answers, shares, the upload and **redacts `/admin/audit`** rows; failed steps are retried until complete. User erasure purges everything. |
| **Observability** | One JSON line per stage with `rid=` (retrieval, rerank score stats/shift, generation, verification), input/output tokens and estimated cost per user (`/admin/usage`), MLflow metrics, `/health` + `/ready` (Chroma, Redis, Gemini, DB). |
| **Security** | RBAC `allowed_doc_ids` enforced **inside** the Chroma `where` filter (and re-checked on keyword hits); retrieved text is fenced in per-request random delimiters + injection logging; per-user daily/monthly token quotas; login lock-out; scrypt; JWT revocation on password change; audit of every query, doc IDs, answer and refusal flag (admin-only). |
| **Quality gates** | `eval/golden_set.jsonl` (exact lookup, table math, multi-hop, must-refuse); Recall@k/MRR; RAGAS Faithfulness ≥ 0.90, Context Precision ≥ 0.70, Answer Relevancy ≥ 0.80, refusal accuracy 100 % — enforced in CI. |

## Quick start (local, one process)
```bash
python3.11 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                                            # set GEMINI_API_KEY (free key: aistudio.google.com)
uvicorn enterprise_rag.api.main:app --port 8000                 # terminal 1   (or ./run_api.sh)
streamlit run frontend/streamlit_app.py                         # terminal 2   (or ./run_ui.sh)
```
Open http://localhost:8501 → *Create account* (the first account is the admin). Without a key it still works in
quote-only mode with local MiniLM embeddings. Windows PowerShell: prefix scripts with `.\` (`.\run_api.bat`).

## Production stack (API workers + Chroma + Redis + ingestion workers + UI)
```bash
cp .env.example .env     # set JWT_SECRET (required) and GEMINI_API_KEY
docker compose up --build -d
docker compose up -d --scale worker=3        # more ingestion workers
docker compose exec api python scripts/calibrate.py --apply --docs sample_data   # or your own corpus
```
Compose starts: `redis`, `chroma` (persistent volume), `api` (`API_WORKERS=4`), `worker` (arq), `ui`. See `docs/DEPLOYMENT.md`.

## Evaluation, calibration, load test
```bash
python scripts/make_golden_set.py --sample                    # or --template for your own documents
python scripts/eval_retrieval.py --fail-under recall@5=0.85,mrr=0.70
python scripts/evaluate.py --metrics heuristic                # offline gate (CI)
pip install -r requirements-eval.txt && python scripts/evaluate.py   # RAGAS with a Gemini judge
python scripts/calibrate.py --apply                           # per-collection RERANK_MIN_SCORE -> Chroma metadata
pip install -r requirements-loadtest.txt && ./scripts/loadtest.sh http://localhost:8000   # 10 / 50 / 100 users
```
Details: `docs/EVALUATION.md`.

## Documents
PDF (PyMuPDF4LLM layout parser → Markdown tables; pypdf fallback; automatic Tesseract OCR for pages with < 50 chars; running headers/footers
removed at ≥ 60 % page frequency; optional Gemini Vision for figures/table images), DOCX (headings, Markdown tables, captions), PPTX (slides, tables, notes),
XLSX (sheet + `A2:E40` cell ranges, SQL table), CSV/TSV (summary chunk + SQL table), HTML, TXT/MD.
Chunking is element-aware: prose 400–600 tokens with 15 % overlap, tables kept whole, figures with captions.

## API
`/auth/*` · `/documents` (upload, list, `/{id}/job`, `/{id}/retry`, `/{id}/share`, delete) · `/chat`, `/chat/stream` (NDJSON: `meta`, `token`, `replace`, `done`) ·
`/chat/usage` · `/admin/users|audit|usage|stats|llm-test` · `/health` · `/ready`. Swagger: `/docs`.

## Testing
`pytest -q tests` (≈ 190 tests). CI: ruff, mypy (advisory), pytest on pinned dependencies with real Chroma/LangGraph/FastAPI/MLflow/Streamlit/Tesseract,
golden-set regression, real-model job (MiniLM + cross-encoder), gitleaks, pip-audit, Docker/compose validation. `pre-commit install` enables the local hooks.

## Known limitations (read before relying on it)
**Verification status**
- This release was built in a sandbox **without internet access**. Executed and tested there: parsers (incl. real Tesseract OCR), chunking, FTS5 keyword index (incl. concurrent processes), RBAC, deletion saga, agent flow (verifier, quotas, degradation, audit), evaluation gates, API handler logic.
- **Not executed there** (written to the vendors' documented APIs, covered by tests that run in CI): real Redis, the arq worker, a Chroma *server*, the Gemini REST APIs (generation, `gemini-embedding-001`, Vision), PyMuPDF4LLM, RAGAS, ONNX Runtime, Locust, mypy, gitleaks. **Push and confirm the first CI run is green; expect to fix small integration issues.**
- `requirements.txt` pins were chosen for Python 3.11 but **not resolved by me**; if pip reports a conflict run `make lock` and commit the result.
- No load-test numbers are included — run `scripts/loadtest.sh` on your hardware.

**Design limits**
- **Licensing:** PyMuPDF / PyMuPDF4LLM are **AGPL-3.0** (commercial license available). Set `PDF_LAYOUT_PARSER=pypdf` (and drop `PyMuPDF*` from `requirements.txt`) if that is unacceptable. Docling is not implemented; DeepEval is not implemented (RAGAS only).
- **Deletion is a saga, not a distributed transaction:** a document is hidden immediately and purged by idempotent, retried steps. Copies in your own **backups, volume snapshots, Redis AOF and Gemini's side** are outside the app's control.
- `api` and `worker` share one data volume (SQLite + uploads) ⇒ **one host**. Multi-host needs PostgreSQL + object storage (not included).
- **Verifier is lexical** (claim words/numbers vs. cited passages): cheap and effective against invented facts, but can miss subtle paraphrase errors or reject valid paraphrases. It does not run for quote-only answers (those are verbatim quotes).
- Token counts/cost are **estimates** (≈ 4 chars/token), not provider invoices. Rate limiting is fixed-window.
- Changing the embedding backend creates a new collection ⇒ documents must be re-uploaded (no automatic migration).
- Gemini Vision output can be wrong on dense charts; such chunks are flagged `vision_used`. Vision is capped per document and off by default.
- Query understanding is heuristic + optional LLM: the acronym glossary is small (extend `data/glossary.json`), page filters are inferred only from phrases like "page 4".
- Table analytics covers common aggregations; LLM-generated SQL runs in a read-only sandbox but can be semantically wrong (the SQL is shown).
- No SSO/OIDC, groups or encryption at rest (use an encrypted volume / proxy-level SSO). RBAC = owner + per-user read shares + admin/user role.
- `RERANK_MIN_SCORE` is a generic default until you run `scripts/calibrate.py --apply` on your corpus.
