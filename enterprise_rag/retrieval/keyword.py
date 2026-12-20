"""Persistent keyword (BM25) search on SQLite FTS5.

Unlike an in-memory index this survives restarts without a rebuild, uses little
RAM for large corpora and is shared by every worker process. One FTS5 table per
user keeps tenants physically separate. Falls back to the in-memory BM25 index
when the local SQLite build lacks FTS5.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path

from .bm25 import IndexRegistry, tokenize

log = logging.getLogger(__name__)

Loader = Callable[[int], Iterable[tuple[str, str, str]]]


def fts5_available() -> bool:
    try:
        c = sqlite3.connect(":memory:")
        c.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        c.close()
        return True
    except sqlite3.Error:
        return False


class FTSKeywordIndex:
    def __init__(self, path: Path, loader: Loader | None = None) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._loader = loader
        self._known: set[int] = set()
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS fts_ready (owner_id INTEGER PRIMARY KEY)")

    @contextmanager
    def _conn(self):  # type: ignore[no-untyped-def]
        conn = sqlite3.connect(self.path, timeout=60, isolation_level=None)  # autocommit; explicit txns
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _table(owner_id: int) -> str:
        return f"fts_{int(owner_id)}"

    def _ensure(self, owner_id: int) -> set[str]:
        """Create the owner's table (and fill it from the vector store once).
        Returns the chunk ids loaded *now* (empty if the table already existed)."""
        loaded: set[str] = set()
        if owner_id in self._known:
            return loaded
        with self._lock, self._conn() as c:
            c.execute("BEGIN IMMEDIATE")  # serialises concurrent workers
            try:
                done = c.execute("SELECT 1 FROM fts_ready WHERE owner_id=?", (owner_id,)).fetchone()
                if done:
                    c.execute("COMMIT")
                    self._known.add(owner_id)
                    return loaded
                t = self._table(owner_id)
                c.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS {t} USING fts5("  # noqa: S608
                    "text, chunk_id UNINDEXED, doc_id UNINDEXED, tokenize='porter unicode61')"
                )
                if self._loader is not None:
                    def rows():  # type: ignore[no-untyped-def]
                        for cid, did, text in self._loader(owner_id):
                            loaded.add(cid)
                            yield " ".join(tokenize(text)), cid, did

                    c.executemany(f"INSERT INTO {t}(text, chunk_id, doc_id) VALUES (?,?,?)", rows())  # noqa: S608
                c.execute("INSERT OR IGNORE INTO fts_ready VALUES (?)", (owner_id,))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        self._known.add(owner_id)
        return loaded

    # ------------------------------------------------------------------ API
    def add_chunks(self, owner_id: int, items: Iterable[tuple[str, str, str]]) -> None:
        already = self._ensure(owner_id)  # ids the one-time rebuild already covered
        rows = [(" ".join(tokenize(text)), cid, did) for cid, did, text in items if cid not in already]
        if not rows:
            return
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            c.executemany(f"INSERT INTO {self._table(owner_id)}(text, chunk_id, doc_id) VALUES (?,?,?)", rows)  # noqa: S608
            c.execute("COMMIT")

    def remove_document(self, owner_id: int, doc_id: str) -> None:
        if not self._table_exists(owner_id):
            return
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute(f"DELETE FROM {self._table(owner_id)} WHERE doc_id = ?", (doc_id,))  # noqa: S608
            c.execute("COMMIT")

    def drop_owner(self, owner_id: int) -> None:
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute(f"DROP TABLE IF EXISTS {self._table(owner_id)}")
            c.execute("DELETE FROM fts_ready WHERE owner_id=?", (owner_id,))
            c.execute("COMMIT")
        self._known.discard(owner_id)

    def _table_exists(self, owner_id: int) -> bool:
        if owner_id in self._known:
            return True
        with self._conn() as c:
            return c.execute("SELECT 1 FROM fts_ready WHERE owner_id=?", (owner_id,)).fetchone() is not None

    def search(
        self, owner_id: int, query: str, k: int, doc_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:
        terms = list(dict.fromkeys(tokenize(query)))[:40]
        if not terms:
            return []
        self._ensure(owner_id)
        match = " OR ".join(f'"{t}"' for t in terms)  # tokens are \w+ only: safe to quote
        t = self._table(owner_id)
        sql = f"SELECT chunk_id, bm25({t}) AS s FROM {t} WHERE {t} MATCH ?"  # noqa: S608
        params: list = [match]
        if doc_ids:
            sql += f" AND doc_id IN ({','.join('?' * len(doc_ids))})"
            params += list(doc_ids)
        sql += " ORDER BY s LIMIT ?"
        params.append(int(k))
        try:
            with self._conn() as c:
                rows = c.execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:  # malformed MATCH etc. - never fail a question
            log.warning("FTS query failed (%s); returning no keyword hits", exc)
            return []
        return [(cid, -float(s)) for cid, s in rows]


def make_keyword_index(path: Path, loader: Loader) -> FTSKeywordIndex | IndexRegistry:
    if fts5_available():
        return FTSKeywordIndex(path, loader)
    log.warning("SQLite FTS5 unavailable - using the in-memory BM25 index (single process only).")
    return IndexRegistry(loader)
