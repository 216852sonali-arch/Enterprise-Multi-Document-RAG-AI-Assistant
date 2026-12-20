"""Layout-aware helpers: running header/footer detection, Markdown element splitting, OCR."""

from __future__ import annotations

import re
from typing import Any

from .segment import Segment

_MD_NOISE = re.compile(r"[*_`#>|]+")
_CAPTION = re.compile(r"^\W*(figure|fig\.?|chart|diagram|image|exhibit)\s*\d+[\s.:)\-–—]", re.I)
_TABLE_CAPTION = re.compile(r"^\W*table\s*\d+[\s.:)\-–—]", re.I)
_IMG_MD = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def norm_line(line: str) -> str:
    """Normalise a line for header/footer comparison (markdown noise and digits removed)."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", _MD_NOISE.sub(" ", line.lower()))).strip()


def detect_running_lines(pages: list[str], ratio: float = 0.60) -> set[str]:
    """Lines at the top/bottom of >= ``ratio`` of the sampled pages (headers, footers, 'Page 4 of 10')."""
    if len(pages) < 3:
        return set()
    counts: dict[str, int] = {}
    for txt in pages:
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        for n in {norm_line(ln) for ln in lines[:3] + lines[-3:] if len(ln.strip()) >= 4}:
            if n:
                counts[n] = counts.get(n, 0) + 1
    need = max(3, int(len(pages) * ratio + 0.9999))
    return {n for n, c in counts.items() if c >= need}


def strip_running_lines(text: str, running: set[str]) -> str:
    if not running:
        return text
    lines = text.splitlines()
    idx = [i for i, ln in enumerate(lines) if ln.strip()]
    edge = set(idx[:3] + idx[-3:])
    return "\n".join(ln for i, ln in enumerate(lines) if not (i in edge and norm_line(ln) in running))


def sample_page_indices(total: int, limit: int = 30) -> list[int]:
    if total <= limit:
        return list(range(total))
    step = total / limit
    return sorted({int(i * step) for i in range(limit)})


def _is_separator(line: str) -> bool:
    return bool(re.match(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", line))


def _table_to_md_rows(lines: list[str]) -> str:
    return "\n".join(ln.rstrip() for ln in lines)


def split_markdown(
    md: str, page: int, section: str = "", extra: dict[str, Any] | None = None
) -> tuple[list[Segment], str]:
    """Split page Markdown into element segments (prose / table / figure).

    Returns ``(segments, last_section)`` so heading context carries to the next page.
    Tables stay intact; a figure caption keeps its image reference text and neighbouring caption.
    """
    extra = dict(extra or {})
    out: list[Segment] = []
    prose: list[str] = []

    def flush_prose() -> None:
        text = "\n".join(prose).strip()
        prose.clear()
        if text:
            out.append(Segment(text, page=page, section=section, kind="text", extra=dict(extra)))

    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("|") and i + 1 < len(lines) and _is_separator(lines[i + 1]):
            flush_prose()
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            table = _table_to_md_rows(lines[i:j])
            caption = ""
            if out and out[-1].kind == "text":  # "Table 3. Revenue" printed just above the table
                prev = out[-1].text.splitlines()
                if prev and _TABLE_CAPTION.match(prev[-1]):
                    caption = prev[-1].strip()
                    rest = "\n".join(prev[:-1]).strip()
                    if rest:
                        out[-1].text = rest
                    else:
                        out.pop()
            out.append(Segment((caption + "\n" if caption else "") + table, page=page, section=section,
                               kind="table", extra=dict(extra)))
            i = j
            continue
        hm = re.match(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$", line)
        if hm:
            flush_prose()
            section = _MD_NOISE.sub("", hm.group(1)).strip()[:150]
            prose.append(line)
            i += 1
            continue
        if _CAPTION.match(stripped) or _IMG_MD.search(stripped):
            flush_prose()
            block = [stripped]
            j = i + 1
            while j < len(lines) and lines[j].strip() and len(block) < 4 and not lines[j].strip().startswith("|"):
                block.append(lines[j].strip())
                j += 1
            text = _IMG_MD.sub("[image]", "\n".join(block)).strip()
            if re.sub(r"\[image\]|\W", "", text):
                out.append(Segment(text, page=page, section=section, kind="figure", extra=dict(extra)))
            i = j
            continue
        prose.append(line)
        i += 1
    flush_prose()
    return out, section


def tesseract_ready() -> bool:
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def ocr_pil_image(image: Any, lang: str = "eng") -> str:
    import pytesseract

    return str(pytesseract.image_to_string(image, lang=lang))
