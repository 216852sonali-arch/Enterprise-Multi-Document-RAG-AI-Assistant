# Deployment

## Option A - single machine, one process (development / small team)
`uvicorn enterprise_rag.api.main:app` + `streamlit run frontend/streamlit_app.py`. Embedded Chroma, in-memory KV, thread ingestion. `API_WORKERS` must stay 1.

## Option B - production stack (docker compose)
```bash
cp .env.example .env            # JWT_SECRET (required), GEMINI_API_KEY, CORS_ORIGINS
docker compose up --build -d
docker compose up -d --scale worker=3
```
| service | role | notes |
|---|---|---|
| `redis` | rate limits, answer cache, quotas, arq queue | AOF persistence; `noeviction` so queue/quota keys are never dropped |
| `chroma` | vector database (server) | `chromadb/chroma:0.5.23` must match `chromadb==` in `requirements.txt`; data in `chroma_data` |
| `api` | FastAPI, `API_WORKERS` (default 4) | refuses to start without Redis + `chroma_http` when workers > 1 |
| `worker` | arq ingestion (`WORKER_CONCURRENCY`, retries) | shares `rag_data` with `api` |
| `ui` | Streamlit | talks to `api` over the compose network |

`api` and `worker` share `/app/data` (SQLite, FTS5, table store, uploads) so they must run on **one host**.

After the first documents are indexed: `docker compose exec api python scripts/calibrate.py --apply --docs <folder>` stores the relevance threshold in the live collection.

### HTTPS and limits
Terminate TLS in a reverse proxy (Caddy/nginx), raise the body limit (`client_max_body_size 500m;`), set `CORS_ORIGINS=https://your.domain`, `ALLOW_REGISTRATION=false` after creating users,
and rate-limit at the proxy as a second layer. Per-user quotas: `QUOTA_DAILY_TOKENS`, `QUOTA_MONTHLY_TOKENS`.

### Scaling beyond one host (not included)
| Today | Replace with |
|---|---|
| SQLite (users, docs, audit, usage, FTS5, tables) | PostgreSQL (+ `tsvector`/OpenSearch for BM25) |
| Shared local volume for uploads | S3/MinIO object storage |
| Single Redis / single Chroma | managed Redis; Qdrant/pgvector or clustered Chroma |

## Operations checklist
- [ ] `/health` (liveness) and `/ready` (readiness) wired to your orchestrator; alert on `ready=false` and on `degraded=true` > 5 min.
- [ ] Ship the JSON logs to your log stack; useful alerts: `llm_error`, `quota_exceeded`, `delete_step_failed`, `injection_suspected`, high `cost_usd`.
- [ ] Back up `rag_data`, `chroma_data`, `redis_data` consistently (stop writers or use volume snapshots). Document retention for backups (deleted data persists there).
- [ ] Run `scripts/loadtest.sh` against a staging copy; set per-user quotas from the results.
- [ ] Re-run `scripts/evaluate.py` (RAGAS) and `scripts/calibrate.py --apply` after changing the embedding model, chunking or corpus. Changing `EMBEDDING_BACKEND` creates a new collection: re-upload documents.
