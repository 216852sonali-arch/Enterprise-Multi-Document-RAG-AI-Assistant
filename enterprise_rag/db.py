"""SQLite persistence: users, documents (ingestion jobs) and chat memory."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class UserExistsError(Exception):
    pass


class DuplicateDocumentError(Exception):
    """The same file content is already queued/processing/ready for this user."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    user_id INTEGER,
    username TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    ip TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(id DESC);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0,
    pages INTEGER NOT NULL DEFAULT 0,
    chunks INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    warnings TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_owner ON documents(owner_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_active_hash
    ON documents(owner_id, sha256) WHERE status IN ('queued','processing','ready');
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    sources TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS doc_shares (
    doc_id TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    granted_by INTEGER,
    created_at TEXT NOT NULL,
    PRIMARY KEY (doc_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_shares_user ON doc_shares(user_id);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    user_id INTEGER NOT NULL,
    rid TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL DEFAULT 'generation',
    model TEXT NOT NULL DEFAULT '',
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_usage_user_ts ON usage(user_id, ts);
CREATE TABLE IF NOT EXISTS owner_versions (
    owner_id INTEGER PRIMARY KEY,
    version INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS login_failures (
    key TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_login_failures ON login_failures(key, ts);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(owner_id, session_id, id);
"""

_DOC_UPDATABLE = {
    "status", "progress", "pages", "chunks", "error", "warnings", "size_bytes", "file_type",
    "source_path", "attempts", "doc_date",
}


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            self._ensure_columns(conn, "documents", {
                "source_path": "TEXT NOT NULL DEFAULT ''",
                "attempts": "INTEGER NOT NULL DEFAULT 0",
                "doc_date": "TEXT NOT NULL DEFAULT ''",
            })
            self._ensure_columns(conn, "audit_log", {
                "doc_ids": "TEXT NOT NULL DEFAULT '[]'",
                "refused": "INTEGER NOT NULL DEFAULT 0",
                "rid": "TEXT NOT NULL DEFAULT ''",
            })
            cols = {r[1] for r in conn.execute("PRAGMA table_info(users)")}
            if "role" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
            if "token_version" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0")
            if "disabled" not in cols:
                conn.execute("ALTER TABLE users ADD COLUMN disabled INTEGER NOT NULL DEFAULT 0")

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
        have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}  # noqa: S608
        for name, ddl in columns.items():
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")  # noqa: S608

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------ users
    def create_user(self, username: str, password_hash: str, role: str | None = None) -> int:
        """Create a user. The very first account becomes the administrator."""
        try:
            with self._conn() as conn:
                conn.execute("BEGIN IMMEDIATE")
                first = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
                cur = conn.execute(
                    "INSERT INTO users (username, password_hash, created_at, role) VALUES (?,?,?,?)",
                    (username, password_hash, _now(), role or ("admin" if first else "user")),
                )
                return int(cur.lastrowid or 0)
        except sqlite3.IntegrityError as exc:
            raise UserExistsError(username) from exc

    def get_user_by_name(self, username: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None

    def change_password(self, user_id: int, new_hash: str) -> None:
        """Set a new password and invalidate every previously issued token."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE users SET password_hash=?, token_version = token_version + 1 WHERE id=?",
                (new_hash, user_id),
            )

    def list_users(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT u.id, u.username, u.role, u.disabled, u.created_at,"
                " (SELECT COUNT(*) FROM documents d WHERE d.owner_id = u.id) AS documents"
                " FROM users u ORDER BY u.id"
            ).fetchall()
        return [dict(r) for r in rows]

    def set_user_disabled(self, user_id: int, disabled: bool) -> bool:
        with self._conn() as conn:
            cur = conn.execute("UPDATE users SET disabled=? WHERE id=?", (1 if disabled else 0, user_id))
            return cur.rowcount > 0

    def delete_user_rows(self, user_id: int) -> bool:
        """Delete the user, their documents (rows), chat memory and version counter."""
        with self._conn() as conn:
            conn.execute("DELETE FROM messages WHERE owner_id=?", (user_id,))
            conn.execute("DELETE FROM documents WHERE owner_id=?", (user_id,))
            conn.execute("DELETE FROM owner_versions WHERE owner_id=?", (user_id,))
            conn.execute("DELETE FROM doc_shares WHERE user_id=?", (user_id,))
            conn.execute("DELETE FROM usage WHERE user_id=?", (user_id,))
            conn.execute(
                "UPDATE audit_log SET username='[deleted user]', detail='[redacted]', ip='' WHERE user_id=?",
                (user_id,),
            )
            cur = conn.execute("DELETE FROM users WHERE id=?", (user_id,))
            return cur.rowcount > 0

    def set_role(self, user_id: int, role: str) -> bool:
        with self._conn() as conn:
            return conn.execute("UPDATE users SET role=? WHERE id=?", (role, user_id)).rowcount > 0

    # ------------------------------------------------------------ access control
    def allowed_documents(self, user_id: int) -> list[dict[str, Any]]:
        """Ready documents the user may read: their own plus those shared with them."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, owner_id, filename, doc_date FROM documents WHERE status='ready' AND"
                " (owner_id=? OR id IN (SELECT doc_id FROM doc_shares WHERE user_id=?))",
                (user_id, user_id),
            ).fetchall()
        return [dict(r) for r in rows]

    def share_document(self, doc_id: str, target_user_id: int, granted_by: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO doc_shares (doc_id, user_id, granted_by, created_at) VALUES (?,?,?,?)",
                (doc_id, target_user_id, granted_by, _now()),
            )

    def unshare_document(self, doc_id: str, target_user_id: int) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM doc_shares WHERE doc_id=? AND user_id=?", (doc_id, target_user_id))

    def list_shares(self, doc_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT s.user_id, u.username FROM doc_shares s JOIN users u ON u.id = s.user_id WHERE s.doc_id=?",
                (doc_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_shares_for_document(self, doc_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM doc_shares WHERE doc_id=?", (doc_id,))

    def documents_in_status(self, status: str, older_than_s: int = 0) -> list[dict[str, Any]]:
        cut = (datetime.now(timezone.utc) - timedelta(seconds=older_than_s)).isoformat(timespec="seconds")
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE status=? AND updated_at <= ?", (status, cut)
            ).fetchall()
        return [self._doc_row(r) for r in rows]

    def bump_attempts(self, doc_id: str) -> int:
        with self._conn() as conn:
            conn.execute("UPDATE documents SET attempts = attempts + 1, updated_at=? WHERE id=?", (_now(), doc_id))
            row = conn.execute("SELECT attempts FROM documents WHERE id=?", (doc_id,)).fetchone()
        return int(row[0]) if row else 0

    # ------------------------------------------------------------------ usage
    def add_usage(
        self, user_id: int, rid: str, stage: str, model: str, input_tokens: int, output_tokens: int, cost: float
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO usage (ts, user_id, rid, stage, model, input_tokens, output_tokens, cost)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (_now(), user_id, rid, stage, model, input_tokens, output_tokens, cost),
            )

    def usage_summary(self, user_id: int | None = None, days: int = 30) -> list[dict[str, Any]]:
        cut = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        sql = ("SELECT u.user_id, COALESCE(us.username, '[deleted]') AS username, SUM(u.input_tokens) AS input_tokens,"
               " SUM(u.output_tokens) AS output_tokens, ROUND(SUM(u.cost), 6) AS cost, COUNT(*) AS calls"
               " FROM usage u LEFT JOIN users us ON us.id = u.user_id WHERE u.ts >= ?")
        args: list[Any] = [cut]
        if user_id is not None:
            sql += " AND u.user_id = ?"
            args.append(user_id)
        sql += " GROUP BY u.user_id ORDER BY cost DESC, output_tokens DESC"
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(sql, args).fetchall()]

    # ------------------------------------------------------------------ audit
    def add_audit(
        self, user_id: int | None, username: str, action: str, detail: str = "", ip: str = "",
        doc_ids: list[str] | None = None, refused: bool = False, rid: str | None = None,
    ) -> None:
        if rid is None:
            from .obs import rid_var

            rid = rid_var.get()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, user_id, username, action, detail, ip, doc_ids, refused, rid)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (_now(), user_id, username, action, detail[:4000], ip,
                 json.dumps(doc_ids or []), 1 if refused else 0, rid or ""),
            )

    def redact_audit_for_document(self, doc_id: str) -> int:
        """GDPR/DPDP: blank queries, answers and filenames of audit rows that touched ``doc_id``."""
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE audit_log SET detail='[redacted: source document deleted]',"
                " doc_ids=REPLACE(doc_ids, ?, '\"[deleted]\"') WHERE doc_ids LIKE ?",
                (f'"{doc_id}"', f'%"{doc_id}"%'),
            )
            return cur.rowcount

    def purge_audit_older_than(self, days: int) -> int:
        if days <= 0:
            return 0
        cut = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        with self._conn() as conn:
            return conn.execute("DELETE FROM audit_log WHERE ts < ?", (cut,)).rowcount

    def list_audit(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, ts, user_id, username, action, detail, ip, doc_ids, refused, rid FROM audit_log"
                " ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._conn() as conn:
            def one(sql: str) -> int:
                return int(conn.execute(sql).fetchone()[0])

            return {
                "users": one("SELECT COUNT(*) FROM users"),
                "documents_ready": one("SELECT COUNT(*) FROM documents WHERE status='ready'"),
                "documents_processing": one("SELECT COUNT(*) FROM documents WHERE status IN ('queued','processing')"),
                "documents_failed": one("SELECT COUNT(*) FROM documents WHERE status='failed'"),
                "chunks": one("SELECT COALESCE(SUM(chunks),0) FROM documents WHERE status='ready'"),
                "messages": one("SELECT COUNT(*) FROM messages"),
                "storage_bytes": one("SELECT COALESCE(SUM(size_bytes),0) FROM documents WHERE status='ready'"),
            }

    # -------------------------------------------------------------- documents
    @staticmethod
    def _doc_row(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["warnings"] = json.loads(d.get("warnings") or "[]")
        except json.JSONDecodeError:
            d["warnings"] = []
        return d

    def create_document(
        self, owner_id: int, filename: str, file_type: str, sha256: str, size_bytes: int,
        source_path: str = "",
    ) -> str:
        doc_id = uuid.uuid4().hex
        now = _now()
        try:
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO documents (id, owner_id, filename, file_type, sha256, size_bytes,"
                    " status, created_at, updated_at, source_path, doc_date)"
                    " VALUES (?,?,?,?,?,?, 'queued', ?, ?, ?, ?)",
                    (doc_id, owner_id, filename, file_type, sha256, size_bytes, now, now,
                     source_path, now[:10]),
                )
        except sqlite3.IntegrityError as exc:
            raise DuplicateDocumentError(sha256) from exc
        return doc_id

    def update_document(self, doc_id: str, **fields: Any) -> None:
        cols = {k: v for k, v in fields.items() if k in _DOC_UPDATABLE}
        if not cols:
            return
        if "warnings" in cols and not isinstance(cols["warnings"], str):
            cols["warnings"] = json.dumps(cols["warnings"])
        assignments = ", ".join(f"{k} = ?" for k in cols)
        with self._conn() as conn:
            conn.execute(
                f"UPDATE documents SET {assignments}, updated_at = ? WHERE id = ?",  # noqa: S608
                (*cols.values(), _now(), doc_id),
            )

    def get_document(self, doc_id: str, owner_id: int | None = None) -> dict[str, Any] | None:
        sql, args = "SELECT * FROM documents WHERE id = ?", [doc_id]
        if owner_id is not None:
            sql += " AND owner_id = ?"
            args.append(owner_id)
        with self._conn() as conn:
            row = conn.execute(sql, args).fetchone()
        return self._doc_row(row) if row else None

    def list_documents(self, owner_id: int) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE owner_id = ? ORDER BY created_at DESC", (owner_id,)
            ).fetchall()
        return [self._doc_row(r) for r in rows]

    def find_document_by_hash(self, owner_id: int, sha256: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE owner_id = ? AND sha256 = ?"
                " AND status IN ('queued','processing','ready') ORDER BY created_at DESC LIMIT 1",
                (owner_id, sha256),
            ).fetchone()
        return self._doc_row(row) if row else None

    def delete_document(self, doc_id: str, owner_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE id = ? AND owner_id = ?", (doc_id, owner_id)
            )
            return cur.rowcount > 0

    def touch_document(self, doc_id: str) -> None:
        """Heartbeat: proves a running job is still alive."""
        with self._conn() as conn:
            conn.execute("UPDATE documents SET updated_at = ? WHERE id = ?", (_now(), doc_id))

    def fail_stale_jobs(self, processing_after: int = 300, queued_after: int = 3600) -> int:
        """Fail jobs whose worker died. Safe with several workers: only jobs whose
        heartbeat (``updated_at``) is older than the thresholds are touched."""
        now = datetime.now(timezone.utc)
        cut_p = (now - timedelta(seconds=processing_after)).isoformat(timespec="seconds")
        cut_q = (now - timedelta(seconds=queued_after)).isoformat(timespec="seconds")
        msg = "The indexing worker stopped (restart or crash) - please upload the file again."
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE documents SET status='failed', error=?, updated_at=? WHERE"
                " (status='processing' AND updated_at < ?) OR (status='queued' AND updated_at < ?)",
                (msg, _now(), cut_p, cut_q),
            )
            return cur.rowcount

    # ------------------------------------------------------- cache versioning
    def bump_version(self, owner_id: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO owner_versions(owner_id, version) VALUES (?, 1)"
                " ON CONFLICT(owner_id) DO UPDATE SET version = version + 1",
                (owner_id,),
            )

    def get_version(self, owner_id: int) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT version FROM owner_versions WHERE owner_id=?", (owner_id,)).fetchone()
        return int(row[0]) if row else 0

    # ------------------------------------------------------- login throttling
    def record_login_failure(self, key: str, ts: float) -> None:
        with self._conn() as conn:
            conn.execute("INSERT INTO login_failures(key, ts) VALUES (?,?)", (key, ts))
            conn.execute("DELETE FROM login_failures WHERE ts < ?", (ts - 86400,))

    def count_login_failures(self, key: str, since: float) -> int:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM login_failures WHERE key=? AND ts >= ?", (key, since)
            ).fetchone()
        return int(row[0])

    def clear_login_failures(self, key: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM login_failures WHERE key=?", (key,))

    # --------------------------------------------------------------- messages
    def add_message(
        self, owner_id: int, session_id: str, role: str, content: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO messages (owner_id, session_id, role, content, sources, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (owner_id, session_id, role, content, json.dumps(sources or []), _now()),
            )

    def get_messages(
        self, owner_id: int, session_id: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Return the most recent ``limit`` messages in chronological order."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content, sources, created_at FROM messages"
                " WHERE owner_id = ? AND session_id = ? ORDER BY id DESC LIMIT ?",
                (owner_id, session_id, limit),
            ).fetchall()
        out = []
        for r in reversed(rows):
            d = dict(r)
            try:
                d["sources"] = json.loads(d["sources"])
            except json.JSONDecodeError:
                d["sources"] = []
            out.append(d)
        return out

    def list_sessions(self, owner_id: int) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT session_id, COUNT(*) AS messages, MAX(created_at) AS last_active,"
                " (SELECT content FROM messages m2 WHERE m2.owner_id = m.owner_id"
                "  AND m2.session_id = m.session_id AND m2.role = 'user'"
                "  ORDER BY m2.id ASC LIMIT 1) AS title"
                " FROM messages m WHERE owner_id = ? GROUP BY session_id"
                " ORDER BY last_active DESC",
                (owner_id,),
            ).fetchall()
        return [
            {**dict(r), "title": (dict(r)["title"] or "")[:80]} for r in rows
        ]

    def delete_session(self, owner_id: int, session_id: str) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM messages WHERE owner_id = ? AND session_id = ?",
                (owner_id, session_id),
            )
            return cur.rowcount
