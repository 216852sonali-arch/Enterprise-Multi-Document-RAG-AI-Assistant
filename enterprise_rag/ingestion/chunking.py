"""Structure-aware chunking with metadata (page, section, row range)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from .parsers import Segment

_SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def make_header(meta: dict[str, Any]) -> str:
    """Contextual header prepended to the text that is embedded / BM25-indexed."""
    parts = [str(meta.get("filename", ""))]
    page = meta.get("page", -1)
    if isinstance(page, int) and page > 0:
        parts.append(f"page {page}")
    if meta.get("sheet"):
        parts.append(f"sheet {meta['sheet']}")
    if meta.get("section"):
        parts.append(str(meta["section"]))
    return " | ".join(p for p in parts if p)


def search_text(text: str, meta: dict[str, Any]) -> str:
    return f"{make_header(meta)}\n{text}"


def _fallback_split(text: str, size: int, overlap: int, seps: list[str]) -> list[str]:
    """Recursive character splitter (used when langchain-text-splitters is absent)."""
    if len(text) <= size:
        return [text]
    sep = ""
    for s in seps:
        if s == "" or s in text:
            sep = s
            break
    pieces = text.split(sep) if sep else list(text)
    remaining = seps[seps.index(sep) + 1:] if sep in seps else []
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = (current + sep + piece) if current else piece
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        if len(piece) > size and remaining:
            chunks.extend(_fallback_split(piece, size, overlap, remaining))
            current = ""
        elif len(piece) > size:
            for i in range(0, len(piece), max(size - overlap, 1)):
                chunks.append(piece[i : i + size])
            current = ""
        else:
            tail = current[-overlap:] if overlap and current else ""
            current = (tail + sep + piece) if tail and len(tail) + len(sep) + len(piece) <= size else piece
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


class TextSplitter:
    """Wraps LangChain's RecursiveCharacterTextSplitter (with a safe fallback)."""

    def __init__(self, size: int, overlap: int) -> None:
        self.size = size
        self.overlap = min(overlap, size // 2)
        self._lc = None
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter

            self._lc = RecursiveCharacterTextSplitter(
                chunk_size=size,
                chunk_overlap=self.overlap,
                separators=_SEPARATORS,
                length_function=len,
            )
        except ImportError:
            self._lc = None

    def split(self, text: str) -> list[str]:
        if len(text) <= self.size:
            return [text.strip()] if text.strip() else []
        if self._lc is not None:
            return [t.strip() for t in self._lc.split_text(text) if t.strip()]
        return _fallback_split(text, self.size, self.overlap, _SEPARATORS)


CHARS_PER_TOKEN = 4  # provider-independent approximation used for all size limits


def approx_tokens(text: str) -> int:
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def _meta_for(base: dict[str, Any], seg_page: int, page_end: int, section: str, kind: str, element: str,
              index: int, extra: dict[str, Any]) -> dict[str, Any]:
    meta = dict(base)
    meta.update(
        page=int(seg_page),
        page_end=int(page_end),
        section=section or "",
        kind=kind,
        element_type=element,
        chunk_index=index,
        ocr_used=bool(extra.get("ocr_used", False)),
        vision_used=bool(extra.get("vision_used", False)),
        sheet=str(extra.get("sheet", "")),
        cell_range=str(extra.get("cell_range", "")),
    )
    return meta


def chunk_segments(
    segments: Iterable[Segment],
    settings: Settings,
    base_meta: dict[str, Any],
    start_index: int = 0,
) -> Iterator[Chunk]:
    """Element-aware chunking (constant memory).

    * **prose**: ``chunk_min_tokens``-``chunk_max_tokens`` tokens (default 400-600), ~15 % overlap;
      short neighbouring pieces of the same section are merged up to the maximum.
    * **tables**: kept whole (split by rows with the header repeated only above ``table_max_chars``).
    * **figures**: one chunk = caption (+ vision description when available).
    * spreadsheet **rows** / dataset **schema**: already sized by the parser.
    """
    from .parsers import split_large_table

    max_chars = settings.chunk_max_tokens * CHARS_PER_TOKEN
    min_chars = settings.chunk_min_tokens * CHARS_PER_TOKEN
    target = (max_chars + min_chars) // 2
    overlap = int(target * settings.chunk_overlap_ratio)
    splitter = TextSplitter(target, overlap)
    doc_id = base_meta["doc_id"]
    index = start_index
    pending: dict[str, Any] | None = None

    def make(text: str, meta_args: dict[str, Any]) -> Chunk | None:
        nonlocal index
        if len(re.findall(r"\w", text)) < 10:  # only punctuation / page numbers
            return None
        ch = Chunk(id=f"{doc_id}:{index}", text=text, metadata=_meta_for(base_meta, index=index, **meta_args))
        index += 1
        return ch

    def flush_pending() -> Chunk | None:
        nonlocal pending
        if pending is None:
            return None
        p, pending = pending, None
        return make(p["text"], dict(seg_page=p["page"], page_end=p["page_end"], section=p["section"],
                                    kind="text", element="prose", extra=p["extra"]))

    for seg in segments:
        element = seg.element_type
        if element == "prose":
            for piece in splitter.split(seg.text):
                if (
                    pending is not None
                    and pending["section"] == (seg.section or "")
                    and len(pending["text"]) < min_chars
                    and len(pending["text"]) + len(piece) + 2 <= max_chars
                    and (seg.page < 0 or pending["page_end"] < 0 or seg.page - pending["page_end"] <= 1)
                ):
                    pending["text"] += "\n\n" + piece
                    pending["page_end"] = max(pending["page_end"], seg.page)
                    pending["extra"] = {**pending["extra"], **seg.extra}
                    continue
                out = flush_pending()
                if out:
                    yield out
                pending = {"text": piece, "page": seg.page, "page_end": seg.page,
                           "section": seg.section or "", "extra": dict(seg.extra)}
            continue

        out = flush_pending()
        if out:
            yield out
        if seg.kind == "table":
            pieces = split_large_table(seg.text, settings.table_max_chars)
        elif len(seg.text) <= int(settings.chunk_size * 2.5) or seg.kind == "figure":
            pieces = [seg.text]
        else:
            pieces = splitter.split(seg.text)
        for piece in pieces:
            ch = make(piece, dict(seg_page=seg.page, page_end=seg.page, section=seg.section, kind=seg.kind,
                                  element=element, extra=seg.extra))
            if ch:
                yield ch
    out = flush_pending()
    if out:
        yield out
