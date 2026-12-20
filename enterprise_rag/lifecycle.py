"""Document deletion with compliance guarantees (GDPR / DPDP "right to erasure").

A transaction cannot span SQLite, Chroma, Redis and the file system, so deletion is a
*saga* of idempotent steps:

1. the document is flagged ``deleting`` - from that instant it is excluded from every
   retrieval (access scopes only contain ``ready`` documents) and from the answer cache;
2. every store is purged: Chroma vectors, keyword (FTS5/BM25) entries, SQL tables,
   cached answers, shares, the audit trail (queries/answers/filenames are redacted),
   and the raw upload;
3. only when all steps succeeded is the document row removed.

If a step fails the document stays ``deleting`` and :meth:`retry_pending` (run by the
sweeper) finishes the job - the data can never silently remain searchable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .obs import log_event

log = logging.getLogger(__name__)


@dataclass
class DeletionResult:
    deleted: bool
    errors: list[str] = field(default_factory=list)
    steps: dict[str, Any] = field(default_factory=dict)


class DocumentLifecycle:
    def __init__(self, db: Any, store: Any, indexes: Any, tables: Any, cache: Any) -> None:
        self.db, self.store, self.indexes, self.tables, self.cache = db, store, indexes, tables, cache

    def delete_document(self, owner_id: int, doc_id: str) -> DeletionResult | None:
        """Returns ``None`` when the document does not exist for this owner."""
        doc = self.db.get_document(doc_id, owner_id)
        if doc is None:
            return None
        self.db.update_document(doc_id, status="deleting")  # step 0: hidden from retrieval immediately
        return self._purge(doc)

    def _purge(self, doc: dict[str, Any]) -> DeletionResult:
        doc_id, owner_id = doc["id"], doc["owner_id"]
        res = DeletionResult(deleted=False)

        def step(name: str, fn: Any) -> None:
            try:
                res.steps[name] = fn()
            except Exception as exc:  # keep going: every other store must still be purged
                res.errors.append(f"{name}: {exc}")
                log_event(log, "delete_step_failed", level=logging.ERROR, doc_id=doc_id, step=name, error=str(exc)[:200])

        step("vectors", lambda: self.store.delete_document(doc_id))
        step("keyword_index", lambda: self.indexes.remove_document(owner_id, doc_id))
        step("tables", lambda: self.tables.drop_document(doc_id) if self.tables else None)
        step("cache", lambda: self.cache.invalidate_doc(doc_id) if self.cache else 0)
        step("audit_redaction", lambda: self.db.redact_audit_for_document(doc_id))
        step("shares", lambda: self.db.delete_shares_for_document(doc_id))
        step("upload", lambda: Path(doc["source_path"]).unlink(missing_ok=True) if doc.get("source_path") else None)

        if res.errors:
            self.db.update_document(doc_id, error=("Deletion incomplete, will retry: " + "; ".join(res.errors))[:500])
            return res
        self.db.delete_document(doc_id, owner_id)
        self.db.bump_version(owner_id)  # invalidates every cached answer key built on the old version
        res.deleted = True
        log_event(log, "document_deleted", doc_id=doc_id, owner_id=owner_id, **{k: v for k, v in res.steps.items() if isinstance(v, int)})
        return res

    def retry_pending(self, older_than_s: int = 30) -> int:
        """Finish deletions that failed half-way. Returns how many completed."""
        done = 0
        for doc in self.db.documents_in_status("deleting", older_than_s):
            if self._purge(doc).deleted:
                done += 1
        return done
