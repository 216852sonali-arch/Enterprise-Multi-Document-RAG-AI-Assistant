"""Per-document SQLite tables for CSV/XLSX data, used for exact aggregations.

Every cell is stored as TEXT in generic columns ``c0..cN`` (the original names
live in the metadata table), so no user-controlled identifier ever reaches SQL.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

MAX_DISTINCT = 40


def _to_float(v: str) -> bool:
    t = re.sub(r"^[\s$€£₹]+", "", v.strip()).replace(",", "").rstrip("%")
    try:
        float(t)
        return True
    except ValueError:
        return False


class SQLRejected(Exception):
    """The SQL was refused by the sandbox or failed to run."""


_SAFE_FUNCTIONS = frozenset(
    "sum avg min max count total round abs replace lower upper length substr substring trim ltrim rtrim "
    "coalesce nullif ifnull iif instr like glob printf typeof strftime date julianday group_concat "
    "sqrt pow power".split()
)


@dataclass
class TableInfo:
    doc_id: str
    owner_id: int
    filename: str
    sheet: str
    table: str
    columns: list[str]
    numeric: list[bool]
    values: dict[str, list[str]] = field(default_factory=dict)  # low-cardinality text columns
    nrows: int = 0


class TableStore:
    def __init__(self, path: Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS tables_meta ("
                " table_name TEXT PRIMARY KEY, doc_id TEXT NOT NULL, owner_id INTEGER NOT NULL,"
                " filename TEXT NOT NULL, sheet TEXT NOT NULL, columns TEXT NOT NULL,"
                " numeric TEXT NOT NULL, vals TEXT NOT NULL, nrows INTEGER NOT NULL)"
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_tm_owner ON tables_meta(owner_id)")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---------------------------------------------------------------- writing
    def writer(self, doc_id: str, owner_id: int, filename: str) -> TableWriter:
        return TableWriter(self, doc_id, owner_id, filename)

    def drop_document(self, doc_id: str) -> None:
        with self._conn() as c:
            names = [r[0] for r in c.execute("SELECT table_name FROM tables_meta WHERE doc_id=?", (doc_id,))]
            for n in names:
                c.execute(f'DROP TABLE IF EXISTS "{n}"')
            c.execute("DELETE FROM tables_meta WHERE doc_id=?", (doc_id,))

    # ---------------------------------------------------------------- reading
    def list_tables(self, owner_id: int, doc_ids: list[str] | None = None) -> list[TableInfo]:
        """Tables of the given documents (``doc_ids`` is an access-checked allow-list; an empty list
        means *none*), or - when ``doc_ids`` is None - all tables owned by ``owner_id``."""
        with self._conn() as c:
            if doc_ids is None:
                rows = c.execute(
                    "SELECT table_name, doc_id, owner_id, filename, sheet, columns, numeric, vals, nrows"
                    " FROM tables_meta WHERE owner_id=?", (owner_id,),
                ).fetchall()
            elif not doc_ids:
                return []
            else:
                marks = ",".join("?" * len(doc_ids))
                rows = c.execute(
                    "SELECT table_name, doc_id, owner_id, filename, sheet, columns, numeric, vals, nrows"
                    f" FROM tables_meta WHERE doc_id IN ({marks})", list(doc_ids),  # noqa: S608
                ).fetchall()
        return [
            TableInfo(d, o, f, s_, t, json.loads(cols), json.loads(num), json.loads(vals), n)
            for t, d, o, f, s_, cols, num, vals, n in rows
        ]

    def query(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._conn() as c:
            return c.execute(sql, params).fetchall()

    def run_sandboxed(
        self, sql: str, allowed_tables: set[str], max_rows: int = 50, timeout_s: float = 5.0
    ) -> tuple[list[str], list[tuple]]:
        """Run *untrusted* (LLM-written) SQL safely.

        Defence in depth: ``query_only`` pragma, an authorizer that permits nothing but
        SELECT over the caller's own tables and a short allow-list of functions (so no
        other tenant's data, no ``sqlite_master``, no ATTACH/PRAGMA/DDL/DML, no
        recursive CTEs), a wall-clock timeout and a hard row cap.
        """
        text = sql.strip().rstrip(";").strip()
        if not re.match(r"(?is)^(select|with)\b", text) or ";" in text or len(text) > 2000:
            raise SQLRejected("only a single SELECT statement is allowed")
        allowed = {t.lower() for t in allowed_tables}
        deadline = time.monotonic() + timeout_s

        def authorizer(action: int, a1: str | None, a2: str | None, _db: str | None, _src: str | None) -> int:
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                return sqlite3.SQLITE_OK if (a1 or "").lower() in allowed else sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION:
                return sqlite3.SQLITE_OK if (a2 or "").lower() in _SAFE_FUNCTIONS else sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_DENY  # INSERT/UPDATE/DELETE/DDL/PRAGMA/ATTACH/RECURSIVE ...

        conn = sqlite3.connect(self.path, timeout=10)
        try:
            conn.execute("PRAGMA query_only = ON")
            conn.set_authorizer(authorizer)
            conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20000)
            try:
                cur = conn.execute(f"SELECT * FROM ({text}) LIMIT {int(max_rows)}")  # noqa: S608
                cols = [d[0] for d in cur.description or []]
                return cols, cur.fetchall()
            except sqlite3.Error as exc:
                raise SQLRejected(str(exc)) from exc
        finally:
            conn.close()


class TableWriter:
    """Streams rows of one or more sheets into SQLite (call begin/rows/end)."""

    def __init__(self, store: TableStore, doc_id: str, owner_id: int, filename: str) -> None:
        self.store, self.doc_id, self.owner_id, self.filename = store, doc_id, owner_id, filename
        self._n = 0
        self._cur: dict | None = None

    def begin(self, sheet: str, columns: list[str]) -> None:
        self.end()
        self._n += 1
        name = f"t_{self.doc_id}_{self._n}"
        cols = ", ".join(f"c{i} TEXT" for i in range(len(columns)))
        with self.store._conn() as c:
            c.execute(f'CREATE TABLE "{name}" ({cols})')
        self._cur = {
            "name": name, "sheet": sheet, "columns": columns, "n": 0,
            "nonempty": [0] * len(columns), "numeric": [0] * len(columns),
            "distinct": [dict() for _ in columns], "overflow": [False] * len(columns),
        }

    def rows(self, rows: list[list[str]]) -> None:
        cur = self._cur
        if cur is None or not rows:
            return
        width = len(cur["columns"])
        clean = []
        for r in rows:
            r = [("" if v is None else str(v)) for v in r[:width]]
            r += [""] * (width - len(r))
            clean.append(r)
            for i, v in enumerate(r):
                if v == "":
                    continue
                cur["nonempty"][i] += 1
                if _to_float(v):
                    cur["numeric"][i] += 1
                if not cur["overflow"][i] and len(v) <= 60:
                    d = cur["distinct"][i]
                    d[v] = d.get(v, 0) + 1
                    if len(d) > MAX_DISTINCT:
                        cur["overflow"][i] = True
                elif len(v) > 60:
                    cur["overflow"][i] = True
        marks = ",".join("?" * width)
        with self.store._conn() as c:
            c.executemany(f'INSERT INTO "{cur["name"]}" VALUES ({marks})', clean)
        cur["n"] += len(clean)

    def end(self) -> None:
        cur, self._cur = self._cur, None
        if cur is None:
            return
        if cur["n"] == 0:
            with self.store._conn() as c:
                c.execute(f'DROP TABLE IF EXISTS "{cur["name"]}"')
            return
        numeric = [
            cur["nonempty"][i] > 0 and cur["numeric"][i] / cur["nonempty"][i] >= 0.9
            for i in range(len(cur["columns"]))
        ]
        values = {
            col: sorted(cur["distinct"][i])
            for i, col in enumerate(cur["columns"])
            if not numeric[i] and not cur["overflow"][i] and cur["distinct"][i]
        }
        with self.store._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO tables_meta VALUES (?,?,?,?,?,?,?,?,?)",
                (cur["name"], self.doc_id, self.owner_id, self.filename, cur["sheet"],
                 json.dumps(cur["columns"]), json.dumps(numeric), json.dumps(values), cur["n"]),
            )

    def abort(self) -> None:
        self._cur = None
        self.store.drop_document(self.doc_id)
