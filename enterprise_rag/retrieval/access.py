"""Access scopes (RBAC) and metadata pre-filters applied *inside* the vector query."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Filters:
    pages: tuple[int, int] | None = None  # inclusive page range
    element_types: list[str] | None = None  # prose | table | figure | ...
    date_from: int | None = None  # yyyymmdd
    date_to: int | None = None

    def is_empty(self) -> bool:
        return not (self.pages or self.element_types or self.date_from or self.date_to)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> Filters:
        d = d or {}
        pages = d.get("pages")
        return cls(
            pages=(int(pages[0]), int(pages[-1])) if pages else None,
            element_types=[str(x) for x in d["element_types"]] if d.get("element_types") else None,
            date_from=_day(d.get("date_from")),
            date_to=_day(d.get("date_to")),
        )

    def matches(self, meta: dict[str, Any]) -> bool:
        page = meta.get("page", -1)
        page_end = meta.get("page_end", page)
        if self.pages and not (page <= self.pages[1] and page_end >= self.pages[0]):  # ranges overlap
            return False
        if self.element_types and meta.get("element_type", "prose") not in self.element_types:
            return False
        day = meta.get("doc_day", 0)
        if self.date_from and day < self.date_from:
            return False
        if self.date_to and day > self.date_to:
            return False
        return True


def _day(v: Any) -> int | None:
    if not v:
        return None
    m = re.fullmatch(r"(\d{4})-?(\d{2})-?(\d{2})", str(v))
    return int("".join(m.groups())) if m else None


@dataclass
class AccessScope:
    """What one user may read: ready documents they own or that were shared with them."""

    user_id: int
    docs: dict[str, int] = field(default_factory=dict)  # doc_id -> owner_id

    @property
    def doc_ids(self) -> list[str]:
        return sorted(self.docs)

    def by_owner(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {}
        for d, o in self.docs.items():
            out.setdefault(o, []).append(d)
        return out

    def restricted_to(self, requested: list[str] | None) -> AccessScope:
        """Intersect with a caller-supplied selection - never widens access."""
        if not requested:
            return self
        return AccessScope(self.user_id, {d: o for d, o in self.docs.items() if d in set(requested)})


class AccessControl:
    def __init__(self, db: Any) -> None:
        self.db = db

    def scope(self, user_id: int, requested: list[str] | None = None) -> AccessScope:
        docs = {d["id"]: d["owner_id"] for d in self.db.allowed_documents(user_id)}
        return AccessScope(user_id, docs).restricted_to(requested)


_PAGE_HINT = re.compile(r"\bpages?\s+(\d{1,4})(?:\s*(?:-|to|and)\s*(\d{1,4}))?\b", re.I)


def infer_filters(question: str) -> Filters:
    """'what does page 4 say' -> pages=(4, 4)."""
    m = _PAGE_HINT.search(question)
    if not m:
        return Filters()
    a = int(m.group(1))
    b = int(m.group(2) or a)
    return Filters(pages=(min(a, b), max(a, b)))
