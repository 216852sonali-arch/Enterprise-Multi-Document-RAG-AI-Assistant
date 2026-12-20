"""Dependency container wiring all components together."""

import logging
import threading
import time
from typing import Any

from .agent.graph import RAGAgent
from .calibration import ThresholdProvider
from .config import Settings
from .db import Database
from .infra.kv import AnswerCache, QuotaManager, RateLimiter, make_kv
from .ingestion.chunking import search_text
from .ingestion.pipeline import ArqDispatcher, IngestionService
from .ingestion.tables import TableStore
from .lifecycle import DocumentLifecycle
from .llm.providers import LLMError, LLMRouter
from .retrieval.access import AccessControl
from .retrieval.embeddings import make_embedder
from .retrieval.hybrid import HybridRetriever
from .retrieval.keyword import make_keyword_index
from .retrieval.reranker import CrossEncoderReranker
from .retrieval.vector_store import make_store
from .security import DBLoginThrottle
from .tracking.mlflow_tracker import Tracker

log = logging.getLogger(__name__)


class Services:
    def __init__(self, settings: Settings, role: str = "api") -> None:
        self.settings = settings
        self.role = role
        settings.ensure_dirs()
        self.jwt_secret = settings.resolved_jwt_secret()
        self.db = Database(settings.sqlite_path)
        self.kv = make_kv(settings.redis_url)

        # ---- multi-worker guards: never fall back to per-process state silently
        if settings.api_workers > 1:
            problems = []
            if self.kv.kind != "redis":
                problems.append("REDIS_URL must be set (rate limits, answer cache and quotas must be shared)")
            if settings.vector_backend.lower() != "chroma_http":
                problems.append("VECTOR_BACKEND must be chroma_http (embedded Chroma is single-process)")
            if problems:
                raise RuntimeError("API_WORKERS > 1 is not safe: " + "; ".join(problems) + ". See docs/DEPLOYMENT.md.")
        if settings.ingest_mode == "queue" and self.kv.kind != "redis":
            raise RuntimeError("INGEST_MODE=queue needs REDIS_URL (arq runs on Redis).")

        self._stop = threading.Event()
        self.embedder = make_embedder(settings)
        self.store = make_store(settings, self.embedder.name)
        self.indexes = make_keyword_index(settings.data_path / "keyword.db", self._load_owner_chunks)
        self.reranker = CrossEncoderReranker(settings.reranker_model, settings.reranker_enabled, settings.rerank_backend)
        self.tracker = Tracker(settings)
        self.llm = LLMRouter(settings)
        self.retriever = HybridRetriever(settings, self.embedder, self.store, self.indexes, self.reranker)
        self.tables = TableStore(settings.tables_path)
        self.access = AccessControl(self.db)
        self.cache = AnswerCache(self.kv, settings.cache_ttl_seconds)
        self.quota = QuotaManager(self.kv, settings.quota_daily_tokens, settings.quota_monthly_tokens)
        self.thresholds = ThresholdProvider(self.store, settings.rerank_min_score)
        self.lifecycle = DocumentLifecycle(self.db, self.store, self.indexes, self.tables, self.cache)
        dispatcher = ArqDispatcher(settings.redis_url) if settings.ingest_mode == "queue" else None
        if role == "worker":
            dispatcher = None
        self.ingestion = IngestionService(
            settings, self.db, self.embedder, self.store, self.indexes, self.tracker, self.tables, dispatcher
        )
        self.ingestion.lifecycle = self.lifecycle
        self.agent = RAGAgent(
            settings, self.db, self.retriever, self.llm, self.tracker, self.tables,
            access=self.access, cache=self.cache, quota=self.quota, thresholds=self.thresholds,
        )
        self.rate_limiter = RateLimiter(self.kv, settings.rate_limit_per_minute)
        self.login_throttle = DBLoginThrottle(self.db, settings.login_max_failures, settings.login_lockout_seconds)
        self.ready = threading.Event()
        self.warmup_error: str = ""
        self._gemini_probe: tuple[float, dict[str, Any]] = (0.0, {})
        self._sweep_once()
        if role == "api":
            threading.Thread(target=self._sweeper, name="housekeeping", daemon=True).start()

    # ------------------------------------------------------------ housekeeping
    def _load_owner_chunks(self, owner_id: int) -> Any:
        for batch in self.store.iter_owner(owner_id):
            for cid, text, meta in batch:
                yield cid, str(meta.get("doc_id", "")), search_text(text, meta)

    def _sweep_once(self) -> None:
        s = self.settings
        n = self.db.fail_stale_jobs(s.stale_processing_seconds, s.stale_queued_seconds)
        if n:
            log.warning("Marked %d stale ingestion job(s) as failed.", n)
        done = self.lifecycle.retry_pending()
        if done:
            log.info("Completed %d pending document deletion(s).", done)

    def _sweeper(self) -> None:
        last_audit_purge = 0.0
        while not self._stop.wait(60):
            try:
                self._sweep_once()
                if time.monotonic() - last_audit_purge > 3600:
                    last_audit_purge = time.monotonic()
                    n = self.db.purge_audit_older_than(self.settings.audit_retention_days)
                    if n:
                        log.info("Purged %d audit rows past retention.", n)
            except Exception:
                log.exception("housekeeping failed")

    def warmup(self) -> None:
        """Load models once so the first user query is fast."""
        try:
            self.embedder.embed_query("warm up")
            self.reranker.load()
            self.llm.current()
            self.llm.warm()
            self.ready.set()
        except Exception as exc:  # surfaced via /health and /ready
            self.warmup_error = str(exc)
            log.exception("Warm-up failed")

    def warmup_async(self) -> None:
        threading.Thread(target=self.warmup, name="warmup", daemon=True).start()

    # --------------------------------------------------------------- operations
    def purge_user(self, user_id: int) -> bool:
        """Delete an account and *all* its data: vectors, keyword index, tables, caches, chats, audit PII."""
        for doc in self.db.list_documents(user_id):
            self.lifecycle.delete_document(user_id, doc["id"])
        try:
            self.indexes.drop_owner(user_id)
            self.cache.invalidate_user(user_id)
        except Exception:
            log.exception("Could not drop indexes/caches for user %s", user_id)
        return self.db.delete_user_rows(user_id)

    def test_llm(self) -> dict[str, Any]:
        """Admin diagnostic: one tiny real call to the configured LLM."""
        provider = self.llm.current()
        if provider is None:
            return {"ok": False, "provider": "none", "error": self.llm.diagnose()}
        t0 = time.perf_counter()
        try:
            out = provider.generate([{"role": "user", "content": "Reply with the single word: OK"}], 8)
            return {"ok": True, "provider": provider.name, "reply": out[:40],
                    "latency_ms": round((time.perf_counter() - t0) * 1000)}
        except LLMError as exc:
            return {"ok": False, "provider": provider.name, "error": str(exc)}

    def _probe_gemini(self) -> dict[str, Any]:
        s = self.settings
        if not s.gemini_api_key:
            return {"status": "not_configured"}
        ts, cached = self._gemini_probe
        if time.monotonic() - ts < 30 and cached:
            return cached
        try:
            import httpx

            r = httpx.get(f"{s.gemini_base_url.rstrip('/')}/models", params={"pageSize": 1},
                          headers={"x-goog-api-key": s.gemini_api_key}, timeout=3.0)
            res = {"status": "ok"} if r.status_code == 200 else {"status": "error", "detail": f"HTTP {r.status_code}"}
        except Exception as exc:
            res = {"status": "unreachable", "detail": str(exc)[:100]}
        self._gemini_probe = (time.monotonic(), res)
        return res

    def readiness(self) -> dict[str, Any]:
        """Dependency health for ``/ready``. Chroma / Redis / database are critical; Gemini only degrades."""
        comps: dict[str, Any] = {}
        try:
            self.db.get_version(0)
            comps["database"] = {"status": "ok"}
        except Exception as exc:
            comps["database"] = {"status": "error", "detail": str(exc)[:100]}
        comps["chroma"] = {"status": "ok" if self.store.ping() else "error",
                           "backend": self.settings.vector_backend}
        comps["redis"] = ({"status": "ok" if self.kv.ping() else "error"} if self.kv.kind == "redis"
                          else {"status": "not_configured", "note": "in-process memory (single worker only)"})
        comps["gemini"] = self._probe_gemini()
        comps["models"] = {"status": "ok" if self.ready.is_set() else "loading", "error": self.warmup_error}
        critical_down = any(comps[k]["status"] == "error" for k in ("database", "chroma", "redis"))
        degraded = comps["gemini"]["status"] in ("error", "unreachable") or comps["models"]["status"] != "ok"
        return {"ready": not critical_down, "degraded": degraded, "components": comps}

    def close(self) -> None:
        self._stop.set()
        self.ingestion.shutdown()
        self.tracker.close()

    def status(self) -> dict[str, Any]:
        return {
            "embedder": self.embedder.name,
            "reranker": "active" if self.reranker.active else "disabled",
            "reranker_backend": self.reranker.active_backend,
            "llm": self.llm.describe(),
            "agent_engine": self.agent.engine,
            "vector_store": type(self.store).__name__,
            "keyword_index": type(self.indexes).__name__,
            "kv": self.kv.kind,
            "ingest_mode": self.settings.ingest_mode,
            "workers": self.settings.api_workers,
            "rerank_min_score": self.thresholds.get(),
            "mlflow": self.tracker.enabled,
            "models_ready": self.ready.is_set(),
            "warmup_error": self.warmup_error,
        }
