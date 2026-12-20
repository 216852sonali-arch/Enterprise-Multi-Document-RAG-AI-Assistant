"""Ingestion pipeline: parse -> chunk -> embed (MiniLM) -> index (Chroma + BM25).

Runs in a background thread pool; documents stream through in bounded batches so
memory stays flat regardless of file size."""

import hashlib
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..config import Settings
from ..db import Database, DuplicateDocumentError
from ..retrieval.embeddings import Embedder
from ..retrieval.vector_store import VectorStore
from ..obs import log_event
from ..vision import make_vision
from ..tracking.mlflow_tracker import Tracker
from .chunking import Chunk, chunk_segments, search_text
from .parsers import SUPPORTED_EXTENSIONS, ParseError, parse_file
from .tables import TableStore

log = logging.getLogger(__name__)

_UNSAFE = re.compile(r"[^A-Za-z0-9._\- ()\[\]]+")


def sanitize_filename(name: str) -> str:
    """Strip directories and unsafe characters from a client-supplied filename."""
    base = Path(name.replace("\\", "/")).name.strip().strip(".")
    base = _UNSAFE.sub("_", base)[:150]
    return base or "upload"


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ThreadDispatcher:
    """Runs ingestion jobs on an in-process thread pool (development / single worker)."""

    kind = "thread"

    def __init__(self, workers: int, runner: Any) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="ingest")
        self._runner = runner

    def dispatch(self, doc_id: str) -> None:
        self._pool.submit(self._runner, doc_id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class ArqDispatcher:
    """Enqueues jobs for the separate ``arq`` worker process (Redis-backed)."""

    kind = "queue"

    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url

    async def _enqueue(self, doc_id: str) -> None:
        from arq import create_pool
        from arq.connections import RedisSettings

        pool = await create_pool(RedisSettings.from_dsn(self.redis_url))
        try:
            await pool.enqueue_job("ingest_document", doc_id, _job_id=f"ingest:{doc_id}:{int(time.time())}")
        finally:
            closer = getattr(pool, "aclose", None) or pool.close
            await closer()

    def dispatch(self, doc_id: str) -> None:
        import asyncio

        asyncio.run(self._enqueue(doc_id))  # called from a worker thread: no running loop here

    def shutdown(self) -> None:
        pass


class IngestionService:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        embedder: Embedder,
        store: VectorStore,
        indexes: Any,  # FTSKeywordIndex | IndexRegistry
        tracker: Tracker,
        tables: TableStore | None = None,
        dispatcher: Any = None,
    ) -> None:
        self.tables = tables
        self.lifecycle: Any = None  # set by Services (DocumentLifecycle)
        self.s = settings
        self.db = db
        self.embedder = embedder
        self.store = store
        self.indexes = indexes
        self.tracker = tracker
        self.vision = make_vision(settings)
        self.dispatcher = dispatcher or ThreadDispatcher(settings.ingest_workers, self.run_job)
        self._lock = threading.Lock()

    def shutdown(self) -> None:
        self.dispatcher.shutdown()

    # ------------------------------------------------------------- submission
    def submit(
        self, owner_id: int, path: Path, filename: str, sha256: str, size_bytes: int
    ) -> tuple[dict[str, Any], bool]:
        """Register a saved upload. Returns (document_row, is_new)."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            path.unlink(missing_ok=True)
            raise ParseError(
                f"Unsupported file type '{ext or 'unknown'}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )
        with self._lock:
            existing = self.db.find_document_by_hash(owner_id, sha256)
            if existing:
                path.unlink(missing_ok=True)
                return existing, False
            try:
                doc_id = self.db.create_document(
                    owner_id, filename, ext.lstrip("."), sha256, size_bytes, source_path=str(path)
                )
            except DuplicateDocumentError:  # another worker won the race
                path.unlink(missing_ok=True)
                existing = self.db.find_document_by_hash(owner_id, sha256)
                if existing is None:
                    raise
                return existing, False
        self._dispatch(doc_id)
        doc = self.db.get_document(doc_id, owner_id)
        assert doc is not None
        return doc, True

    def _dispatch(self, doc_id: str) -> None:
        try:
            self.dispatcher.dispatch(doc_id)
        except Exception as exc:  # zero silent failures: a lost job is a visible failure
            log_event(log, "dispatch_failed", level=logging.ERROR, doc_id=doc_id, error=str(exc)[:200])
            self.db.update_document(doc_id, status="failed", error=f"Could not queue the indexing job: {exc}"[:500])

    def retry(self, owner_id: int, doc_id: str) -> dict[str, Any] | None:
        """Re-run a failed job from the retained upload. ``None`` if it cannot be retried."""
        doc = self.db.get_document(doc_id, owner_id)
        if doc is None or doc["status"] != "failed":
            return None
        if not doc.get("source_path") or not Path(doc["source_path"]).exists():
            return None
        self.db.update_document(doc_id, status="queued", error="", progress=0.0)
        self._dispatch(doc_id)
        return self.db.get_document(doc_id, owner_id)

    def run_job(self, doc_id: str) -> None:
        """Entry point for a thread (dev) or an arq worker (production)."""
        doc = self.db.get_document(doc_id)
        if doc is None or doc["status"] not in ("queued", "processing"):
            return  # deleted meanwhile, or another worker already finished it (idempotent)
        attempts = self.db.bump_attempts(doc_id)
        path = Path(doc["source_path"]) if doc.get("source_path") else None
        if path is None or not path.exists():
            self._fail(doc["owner_id"], doc_id, "The uploaded file is no longer available - please upload it again.")
            return
        log_event(log, "ingest_start", doc_id=doc_id, filename=doc["filename"], attempt=attempts)
        self._run(doc_id, doc["owner_id"], path, doc["filename"])

    # -------------------------------------------------------------- the job
    def _still_exists(self, doc_id: str) -> bool:
        d = self.db.get_document(doc_id)
        return d is not None and d["status"] != "deleting"

    def _run(self, doc_id: str, owner_id: int, path: Path, filename: str) -> None:
        t_start = time.perf_counter()
        warnings: list[str] = []
        n_chunks = 0
        max_page = 0
        embed_s = 0.0
        try:
            self.db.update_document(doc_id, status="processing", progress=0.0)
            self._purge_partial(owner_id, doc_id)  # idempotent: a retry never duplicates chunks
            row = self.db.get_document(doc_id) or {}
            base_meta = {
                "doc_id": doc_id,
                "owner_id": owner_id,
                "filename": filename,
                "file_type": path.suffix.lower().lstrip("."),
                "doc_day": int(str(row.get("doc_date") or "1970-01-01").replace("-", "")[:8] or 0),
            }
            batch: list[Chunk] = []
            last_progress = 0.0
            sink = None
            if self.tables is not None and path.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xlsm"}:
                sink = self.tables.writer(doc_id, owner_id, filename)

            last_beat = time.monotonic()

            def segments():  # wraps parser to capture progress/pages + heartbeat
                nonlocal max_page, last_progress, last_beat
                for seg in parse_file(path, self.s, warnings, sink, self.vision):
                    if time.monotonic() - last_beat > 15:
                        self.db.touch_document(doc_id)  # proves the job is alive (slow OCR / huge pages)
                        last_beat = time.monotonic()
                    if seg.page > max_page:
                        max_page = seg.page
                    if seg.progress is not None:
                        last_progress = seg.progress
                    yield seg

            def flush() -> None:
                nonlocal batch, n_chunks, embed_s
                if not batch:
                    return
                texts = [search_text(c.text, c.metadata) for c in batch]
                t0 = time.perf_counter()
                vectors = self.embedder.embed_documents(texts)
                embed_s += time.perf_counter() - t0
                self.store.upsert(
                    [c.id for c in batch], vectors, [c.text for c in batch],
                    [c.metadata for c in batch],
                )
                self.indexes.add_chunks(
                    owner_id, [(c.id, doc_id, t) for c, t in zip(batch, texts)]
                )
                n_chunks += len(batch)
                batch = []
                self.db.update_document(
                    doc_id, chunks=n_chunks, pages=max_page, progress=min(last_progress, 0.99)
                )

            for chunk in chunk_segments(segments(), self.s, base_meta):
                batch.append(chunk)
                if len(batch) >= self.s.embed_batch_size:
                    if not self._still_exists(doc_id):
                        raise _Cancelled()
                    flush()
            flush()

            if n_chunks == 0:
                raise ParseError("No indexable text was found in this file.")
            if not self._still_exists(doc_id):
                raise _Cancelled()
            self.db.update_document(
                doc_id, status="ready", progress=1.0, chunks=n_chunks, pages=max_page,
                warnings=warnings, error="",
            )
            self.db.bump_version(owner_id)
            elapsed = time.perf_counter() - t_start
            size_mb = path.stat().st_size / 1_048_576 if path.exists() else 0.0
            self.tracker.log_ingestion(
                {
                    "total_s": elapsed,
                    "embed_s": embed_s,
                    "chunks": float(n_chunks),
                    "pages": float(max_page),
                    "size_mb": size_mb,
                    "chunks_per_s": n_chunks / elapsed if elapsed else 0.0,
                }
            )
            log.info("Indexed %s: %d chunks in %.1fs", filename, n_chunks, elapsed)
        except _Cancelled:
            self._cleanup_index(owner_id, doc_id)
            log.info("Ingestion of %s cancelled (document deleted).", filename)
        except ParseError as exc:
            self._fail(owner_id, doc_id, str(exc))
        except Exception as exc:  # unexpected - never leave a job stuck
            log.exception("Ingestion failed for %s", filename)
            self._fail(owner_id, doc_id, f"Unexpected error while indexing: {exc}")
        finally:
            row = self.db.get_document(doc_id)
            done = row is None or row["status"] == "ready"
            exhausted = row is not None and row["status"] == "failed" and row.get("attempts", 0) >= self.s.ingest_max_attempts
            if (done or exhausted) and not self.s.keep_uploads:
                try:
                    path.unlink(missing_ok=True)  # failed jobs keep the file so POST /retry can re-run them
                except OSError:
                    log.warning("Could not delete temporary upload %s", path)

    def _purge_partial(self, owner_id: int, doc_id: str) -> None:
        try:
            self.store.delete_document(doc_id)
            self.indexes.remove_document(owner_id, doc_id)
            if self.tables is not None:
                self.tables.drop_document(doc_id)
        except Exception:
            log.exception("could not clear partial index for %s", doc_id)

    def _cleanup_index(self, owner_id: int, doc_id: str) -> None:
        try:
            self.store.delete_document(doc_id)
        except Exception:
            log.exception("Vector cleanup failed for %s", doc_id)
        if self.tables is not None:
            try:
                self.tables.drop_document(doc_id)
            except Exception:
                log.exception("Table cleanup failed for %s", doc_id)
        try:
            self.indexes.remove_document(owner_id, doc_id)
        except Exception:
            log.exception("Keyword-index cleanup failed for %s", doc_id)
        self.db.bump_version(owner_id)

    def _fail(self, owner_id: int, doc_id: str, message: str) -> None:
        self._cleanup_index(owner_id, doc_id)
        self.db.update_document(doc_id, status="failed", error=message[:500], progress=0.0)

    # ------------------------------------------------------------- deletion
    def delete_document(self, owner_id: int, doc_id: str) -> bool:
        """Compatibility wrapper - the real work is :class:`DocumentLifecycle`."""
        if self.lifecycle is None:
            raise RuntimeError("lifecycle service not attached")
        return self.lifecycle.delete_document(owner_id, doc_id) is not None


class _Cancelled(Exception):
    pass
