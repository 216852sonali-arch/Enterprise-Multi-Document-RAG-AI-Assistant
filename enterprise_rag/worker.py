"""arq worker: ``arq enterprise_rag.worker.WorkerSettings`` (needs REDIS_URL).

Runs the heavy ingestion pipeline outside the API processes so uploads never block
chat traffic, with automatic retries and job status stored in the shared database.
"""

import asyncio
import logging
import os
from typing import Any

from .config import Settings
from .obs import setup_logging

log = logging.getLogger(__name__)


async def startup(ctx: dict[str, Any]) -> None:
    from .services import Services

    settings = Settings.from_env()
    setup_logging(settings.log_level, settings.log_json)
    ctx["services"] = Services(settings, role="worker")
    ctx["services"].warmup()  # load the embedding model once, up front


async def shutdown(ctx: dict[str, Any]) -> None:
    ctx["services"].close()


async def ingest_document(ctx: dict[str, Any], doc_id: str) -> str:
    svc = ctx["services"]
    await asyncio.get_running_loop().run_in_executor(None, svc.ingestion.run_job, doc_id)
    doc = svc.db.get_document(doc_id)
    return doc["status"] if doc else "deleted"


try:  # arq is optional at import time so the rest of the package works without it
    from arq.connections import RedisSettings

    class WorkerSettings:
        functions = [ingest_document]
        on_startup = startup
        on_shutdown = shutdown
        redis_settings = RedisSettings.from_dsn(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
        max_jobs = int(os.getenv("WORKER_CONCURRENCY", "2"))
        job_timeout = 2 * 3600
        max_tries = int(os.getenv("INGEST_MAX_ATTEMPTS", "3"))
        keep_result = 3600
except ImportError:  # pragma: no cover
    log.debug("arq not installed - WorkerSettings unavailable")
