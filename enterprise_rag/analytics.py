"""Exact aggregations over uploaded tables (sum / average / min / max / count,
optional group-by, filter and top-N) - computed with SQL, never guessed.

The planner is deterministic (no LLM needed): it matches words of the question
against real column names / values and only ever builds SQL from identifiers it
generated itself (``c0``, ``c1`` ...), so there is no injection surface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .ingestion.tables import SQLRejected, TableInfo, TableStore

_AGG_PATTERNS = [
    ("avg", re.compile(r"\b(average|mean|avg)\b")),
    ("sum", re.compile(r"\b(total|sum|overall|combined|altogether)\b")),
    ("max", re.compile(r"\b(maximum|max|highest|largest|biggest|greatest|most)\b")),
    ("min", re.compile(r"\b(minimum|min|lowest|smallest|least|fewest|cheapest)\b")),
    ("count", re.compile(r"\b(how many|count|number of)\b")),
]
_GROUP = re.compile(r"\b(?:by|per|for each|each|across|grouped by|group by)\s+(?:the\s+)?([a-z0-9_ \-]+)")
_WHICH = re.compile(
    r"\b(?:which|what)\s+([a-z0-9_ \-]+?)\s+(?:has|had|have|with|is|are|was)\s+(?:the\s+)?"
    r"(highest|lowest|most|least|largest|smallest|biggest|greatest|fewest|maximum|minimum)\s+([a-z0-9_ \-]+)"
)
_TOP = re.compile(r"\b(top|bottom)\s+(\d+)?")
_SQL_AGG = {"sum": "SUM", "avg": "AVG", "max": "MAX", "min": "MIN"}


def _norm(s: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", s.lower().replace("_", " "))
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]


@dataclass
class AnalyticsResult:
    text: str
    filename: str
    doc_id: str
    sql_description: str


def _find_columns(q_tokens: list[str], t: TableInfo) -> list[int]:
    """Indices of columns whose every name token occurs in the question."""
    qset = set(q_tokens)
    found = []
    for i, name in enumerate(t.columns):
        toks = _norm(name)
        if toks and all(tok in qset for tok in toks):
            found.append(i)
    # prefer longer (more specific) names; drop columns fully covered by a longer match
    found.sort(key=lambda i: -len(_norm(t.columns[i])))
    kept: list[int] = []
    covered: set[str] = set()
    for i in found:
        toks = set(_norm(t.columns[i]))
        if toks <= covered and len(toks) == 1 and kept:
            continue
        kept.append(i)
        covered |= toks
    return kept


def _col_in(phrase: str, t: TableInfo, want_numeric: bool | None) -> int | None:
    toks = _norm(phrase)
    best, best_len = None, 0
    for i, name in enumerate(t.columns):
        if want_numeric is not None and t.numeric[i] != want_numeric:
            continue
        ct = _norm(name)
        if ct and all(x in toks for x in ct) and len(ct) > best_len:
            best, best_len = i, len(ct)
    return best


_ANCHOR_SKIP = {"fy", "yoy", "q1", "q2", "q3", "q4", "i", "csv", "xlsx"}


def unmatched_anchors(question: str, t: TableInfo) -> list[str]:
    """Entities / years in the question that the table knows nothing about.

    "What was ACME total revenue in FY2025?" must not be answered from sales.csv just because it has a
    ``revenue`` column: ``ACME`` and ``2025`` are not in that table's name, columns or values.
    """
    vocab: set[str] = set(_norm(t.filename)) | set(_norm(t.sheet))
    for name in t.columns:
        vocab |= set(_norm(name))
    for vals in t.values.values():
        for v in vals:
            vocab |= set(_norm(v))
    anchors = [
        w for m in re.finditer(r"(?<=[a-z0-9,)] )[A-Z][A-Za-z0-9&\-]{2,}", question) for w in [m.group(0)]
    ]
    anchors += re.findall(r"\b(?:19|20)\d{2}\b", question)
    anchors += [m.group(0) for m in re.finditer(r"\bFY\s?\d{2,4}\b", question)]
    missing = []
    for a in anchors:
        toks = _norm(a)
        if a.lower() in _ANCHOR_SKIP or not toks:
            continue
        if any(tok not in vocab for tok in toks):
            missing.append(a)
    return missing


def _fmt(v: object) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else str(v)
    return str(v)


def answer_from_tables(
    question: str, store: TableStore, owner_id: int, doc_ids: list[str] | None = None
) -> AnalyticsResult | None:
    q = question.lower()
    tables = store.list_tables(owner_id, doc_ids)
    if not tables:
        return None

    agg = next((name for name, pat in _AGG_PATTERNS if pat.search(q)), None)
    which = _WHICH.search(q)
    top = _TOP.search(q)
    if agg is None and not which and not top:
        return None

    q_tokens = _norm(q)
    scored = []
    for t in tables:
        if unmatched_anchors(question, t):  # the question is about something this table does not contain
            continue
        cols = _find_columns(q_tokens, t)
        fname = set(_norm(t.filename))
        bonus = 0.5 * len(fname & set(q_tokens))
        scored.append((len(cols) + bonus, cols, t))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    best_score, cols, t = scored[0]
    if not cols and agg != "count":
        return None

    # ---- measure column (numeric) -----------------------------------------
    num_cols = [i for i in cols if t.numeric[i]]
    txt_cols = [i for i in cols if not t.numeric[i]]
    group_idx: int | None = None
    measure: int | None = None
    descending = True
    limit: int | None = None
    label_agg = agg

    if which:
        group_idx = _col_in(which.group(1), t, False)
        measure = _col_in(which.group(3), t, True)
        word = which.group(2)
        descending = word in {"highest", "most", "largest", "biggest", "greatest", "maximum"}
        label_agg = "sum"
        limit = 1
        if group_idx is None or measure is None:
            return None
    else:
        gm = _GROUP.search(q)
        if gm:
            group_idx = _col_in(gm.group(1), t, False)
        if top:
            descending = top.group(1) == "top"
            limit = int(top.group(2)) if top.group(2) else 5
            label_agg = agg if agg in _SQL_AGG else "sum"
        if label_agg in _SQL_AGG:
            if not num_cols:
                return None
            measure = num_cols[0]
        if group_idx is None and top and txt_cols:
            group_idx = txt_cols[0]

    if label_agg == "count" and group_idx is None and measure is None:
        pass
    elif label_agg in _SQL_AGG and measure is None:
        return None
    if group_idx is not None and group_idx == measure:
        return None

    # ---- filters: mentioned values of categorical columns ------------------
    where, params, filt_desc = [], [], []
    for i in txt_cols + [j for j in range(len(t.columns)) if j not in cols]:
        if t.numeric[i] or i == group_idx:
            continue
        for val in t.values.get(t.columns[i], []):
            if len(val) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(val.lower())}(?![a-z0-9])", q):
                where.append(f"LOWER(c{i}) = ?")
                params.append(val.lower())
                filt_desc.append(f"{t.columns[i]} = {val}")
                break

    if label_agg == "count":
        rows_word = re.search(r"\b(rows?|records?|entries|lines|observations)\b", q) is not None
        named = best_score >= 0.5 or len(tables) == 1
        anchored = (rows_word and named) or group_idx is not None or bool(filt_desc)
        if not anchored:  # e.g. "how many days per week ..." is NOT a table question
            return None

    num_expr = lambda i: f"CAST(REPLACE(REPLACE(c{i}, ',', ''), '$', '') AS REAL)"  # noqa: E731
    if measure is not None:
        where.append(f"c{measure} <> ''")
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    if label_agg == "count":
        select = "COUNT(*)"
    else:
        select = f"{_SQL_AGG[label_agg]}({num_expr(measure)})"  # type: ignore[arg-type]

    if group_idx is not None:
        order = "DESC" if descending else "ASC"
        sql = (
            f"SELECT c{group_idx}, {select} AS v FROM \"{t.table}\"{where_sql} "
            f"GROUP BY c{group_idx} ORDER BY v {order} LIMIT {int(limit or 25)}"
        )
    else:
        sql = f'SELECT {select} AS v FROM "{t.table}"{where_sql}'
    rows = store.query(sql, tuple(params))
    if not rows:
        return None

    what = {"sum": "total", "avg": "average", "max": "maximum", "min": "minimum", "count": "row count"}[label_agg or "count"]
    measure_name = t.columns[measure] if measure is not None else "rows"
    desc = f"{what} of {measure_name}" if measure is not None else "number of rows"
    if group_idx is not None:
        desc += f" by {t.columns[group_idx]}"
    if filt_desc:
        desc += f" where {', '.join(filt_desc)}"
    if group_idx is not None:
        body = "\n".join(f"- {r[0] or '(blank)'}: {_fmt(r[1])}" for r in rows)
    else:
        body = f"{_fmt(rows[0][0])}"
    src = f"{t.filename}" + (f" (sheet '{t.sheet}')" if t.sheet else "")
    text = f"Computed exactly from {src} ({t.nrows} rows) - {desc}:\n{body}"
    return AnalyticsResult(text=text, filename=t.filename, doc_id=t.doc_id, sql_description=desc)


# ---------------------------------------------------------------------------
# LLM-assisted SQL for questions the deterministic planner cannot express
# (joins between uploaded tables, ratios, percentages, custom formulas ...)
# ---------------------------------------------------------------------------
_ANALYTIC_HINT = re.compile(
    r"\b(average|mean|total|sum|count|how many|number of|percent|percentage|ratio|share|growth|"
    r"difference|compare|per|each|rank|ranking|highest|lowest|top|bottom|maximum|minimum|"
    r"median|correlat|trend|by month|by year|between|greater than|less than|more than|over|under)\b"
)
_SQL_SYSTEM = (
    "You write ONE SQLite SELECT statement that answers the question using ONLY the tables below. "
    "Every column is stored as TEXT. For arithmetic use CAST(REPLACE(REPLACE(cN, ',', ''), '$', '') AS REAL) "
    "and skip blanks (cN <> ''). Refer to columns by their cN identifiers, never by their display names. "
    "Return only the SQL, no explanation, no markdown."
)


def _schema_text(tables: list[TableInfo]) -> str:
    out = []
    for t in tables:
        cols = []
        for i, name in enumerate(t.columns):
            kind = "numeric" if t.numeric[i] else "text"
            vals = t.values.get(name)
            extra = f"; values: {', '.join(vals[:8])}" if vals else ""
            cols.append(f"  c{i} = {name} ({kind}{extra})")
        src = t.filename + (f" / sheet {t.sheet}" if t.sheet else "")
        out.append(f"TABLE {t.table}  -- {src}, {t.nrows} rows\n" + "\n".join(cols))
    return "\n\n".join(out)


def _extract_sql(text: str) -> str:
    text = re.sub(r"(?is)```(?:sql)?", "", text).strip()
    m = re.search(r"(?is)\b(select|with)\b.*", text)
    return (m.group(0) if m else "").strip().rstrip(";").strip()


def answer_with_generated_sql(
    question: str,
    store: TableStore,
    owner_id: int,
    provider,  # type: ignore[no-untyped-def]  # LLMProvider
    doc_ids: list[str] | None = None,
) -> AnalyticsResult | None:
    q = question.lower()
    if provider is None or not _ANALYTIC_HINT.search(q):
        return None
    tables = store.list_tables(owner_id, doc_ids)
    q_tokens = _norm(q)
    ranked = []
    for t in tables:
        if unmatched_anchors(question, t):
            continue
        score = len(_find_columns(q_tokens, t)) + 0.5 * len(set(_norm(t.filename)) & set(q_tokens))
        if score > 0:
            ranked.append((score, t))
    if not ranked:
        return None  # nothing in the question refers to any uploaded table
    ranked.sort(key=lambda x: -x[0])
    chosen = [t for _, t in ranked[:3]]

    try:
        raw = provider.generate(
            [
                {"role": "system", "content": _SQL_SYSTEM},
                {"role": "user", "content": f"{_schema_text(chosen)}\n\nQuestion: {question}\n\nSQL:"},
            ],
            220,
        )
    except Exception:  # LLMError or network problem: just fall back to normal retrieval
        return None
    sql = _extract_sql(raw)
    if not sql:
        return None
    try:
        cols, rows = store.run_sandboxed(sql, {t.table for t in chosen})
    except SQLRejected:
        return None
    if not rows:
        return None

    label = {}
    if len(chosen) == 1:
        label = {f"c{i}": n for i, n in enumerate(chosen[0].columns)}
    header = [label.get(c, c) for c in cols]
    lines = [" | ".join(header)] + [" | ".join(_fmt(v) for v in r) for r in rows[:25]]
    src = ", ".join(sorted({t.filename for t in chosen}))
    text = (
        f"Computed from {src} with generated SQL (verify the query if the result matters):\n"
        + "\n".join(lines)
        + f"\nSQL: {sql[:600]}"
    )
    return AnalyticsResult(text=text, filename=chosen[0].filename, doc_id=chosen[0].doc_id, sql_description="generated SQL")
