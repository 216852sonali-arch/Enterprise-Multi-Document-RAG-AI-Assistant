"""Shared helper for the evaluation scripts: index a folder into a throw-away environment."""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enterprise_rag.config import Settings  # noqa: E402
from enterprise_rag.ingestion.parsers import SUPPORTED_EXTENSIONS  # noqa: E402
from enterprise_rag.ingestion.pipeline import sha256_of_file  # noqa: E402
from enterprise_rag.services import Services  # noqa: E402


def build_env(docs_dir: str, **overrides):  # type: ignore[no-untyped-def]
    """Returns ``(services, user_id)`` with every supported file in ``docs_dir`` indexed."""
    base = Settings.from_env()
    settings = base.with_overrides(
        data_dir=tempfile.mkdtemp(prefix="rag_eval_"), mlflow_enabled=False, redis_url="", ingest_mode="thread",
        api_workers=1, log_json=False, **overrides,
    )
    if settings.vector_backend.lower() == "chroma_http":  # evaluation never touches the live collection
        settings = settings.with_overrides(vector_backend="chroma")
    svc = Services(settings)
    uid = svc.db.create_user("evaluator", "x")
    ids = []
    for p in sorted(Path(docs_dir).iterdir()):
        if p.suffix.lower() in SUPPORTED_EXTENSIONS:
            work = settings.upload_path / f"eval_{p.name}"
            work.write_bytes(p.read_bytes())
            # keep the original filename so golden cases can reference it
            doc, _ = svc.ingestion.submit(uid, work, p.name, sha256_of_file(p), p.stat().st_size)
            ids.append(doc["id"])
    for d in ids:
        while (row := svc.db.get_document(d)) and row["status"] in ("queued", "processing"):
            time.sleep(0.1)
        if row and row["status"] == "failed":
            print(f"  ! {row['filename']}: {row['error']}", file=sys.stderr)
    svc.reranker.load()
    return svc, uid
