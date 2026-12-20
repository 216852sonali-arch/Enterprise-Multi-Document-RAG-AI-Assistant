"""Streaming parsers for PDF, DOCX, CSV/TSV, XLSX and plain-text files.

Every parser is a *generator* of :class:`Segment` objects so that very large
files are processed with constant memory, page by page / batch by batch.
"""

from __future__ import annotations

import codecs
import csv
import math
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..config import Settings
from .layout import (
    detect_running_lines,
    ocr_pil_image,
    sample_page_indices,
    split_markdown,
    strip_running_lines,
    tesseract_ready,
)
from .segment import Segment

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".pptx", ".csv", ".tsv", ".xlsx", ".xlsm", ".html", ".htm",
    ".txt", ".md", ".markdown", ".log",
}


class ParseError(Exception):
    """A file could not be parsed; the message is safe to show to users."""


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
_BULLET_START = re.compile(r"^\s*([\u2022\u25cf\u25aa\-\*\u2013]|\d+[.)])\s")


def clean_text(text: str) -> str:
    """Normalise extracted text (ligatures, hyphenation, hard line wraps)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text.replace("\x00", ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate wrapped words
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    # Join hard-wrapped lines that do not end a sentence (single \n only).
    text = re.sub(r"(?<![\n.:;!?])\n(?![\n\u2022\u25cf\u25aa\-\*\u2013\d])", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


def detect_encoding(path: Path, sample_bytes: int = 1_048_576) -> str:
    """Pick the first encoding that decodes a sample of the file strictly."""
    with open(path, "rb") as fh:
        sample = fh.read(sample_bytes)
    for enc in _ENCODINGS:
        try:
            codecs.getincrementaldecoder(enc)(errors="strict").decode(sample, final=False)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _fmt_value(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return str(int(v)) if v.is_integer() else f"{v:g}"
    if hasattr(v, "isoformat"):
        try:
            return v.isoformat(sep=" ") if hasattr(v, "hour") else v.isoformat()
        except TypeError:
            return str(v)
    return str(v).strip()


class RowBatcher:
    """Groups tabular rows into text segments of roughly ``max_chars``."""

    MAX_CELL = 300

    def __init__(self, columns: list[str], max_chars: int, label: str = "", sheet: str = "") -> None:
        self.columns = columns
        self.max_chars = max_chars
        self.label = label
        self.sheet = sheet
        self._lines: list[str] = []
        self._size = 0
        self._first = 0
        self._last = 0

    def add(self, row_no: int, values: list[str]) -> Segment | None:
        parts = []
        for col, val in zip(self.columns, values):
            if val != "":
                parts.append(f"{col}: {val[: self.MAX_CELL]}")
        if not parts:
            return None
        line = f"[row {row_no}] " + "; ".join(parts)
        out = None
        if self._lines and self._size + len(line) > self.max_chars:
            out = self.flush()
        if not self._lines:
            self._first = row_no
        self._lines.append(line)
        self._size += len(line) + 1
        self._last = row_no
        return out

    def flush(self) -> Segment | None:
        if not self._lines:
            return None
        section = f"{self.label + ' ' if self.label else ''}rows {self._first}-{self._last}".strip()
        extra: dict[str, Any] = {}
        if self.sheet:  # real Excel coordinates, e.g. A2:E40
            from openpyxl.utils import get_column_letter

            extra = {"sheet": self.sheet,
                     "cell_range": f"A{self._first}:{get_column_letter(len(self.columns))}{self._last}"}
        seg = Segment("\n".join(self._lines), section=section, kind="rows", extra=extra)
        self._lines, self._size = [], 0
        return seg


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------
class _PdfOcr:
    """OCR for image-only pages of the pypdf fallback path (pypdfium2 renders, Tesseract reads)."""

    def __init__(self, path: Path, settings: Settings) -> None:
        self.settings = settings
        self.pages_done = 0
        self._pdf = None
        self.error = ""
        try:
            import pypdfium2

            if not tesseract_ready():
                raise RuntimeError("Tesseract binary not found")
            self._pdf = pypdfium2.PdfDocument(str(path))
        except Exception as exc:
            self.error = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__

    @property
    def available(self) -> bool:
        return self._pdf is not None

    def page_text(self, index: int) -> str:
        if not self.available or self.pages_done >= self.settings.ocr_max_pages:
            return ""
        try:
            image = self._pdf[index].render(scale=2.0).to_pil()  # type: ignore[index]
            self.pages_done += 1
            return ocr_pil_image(image, self.settings.ocr_languages)
        except Exception:
            return ""

    def close(self) -> None:
        try:
            if self._pdf is not None:
                self._pdf.close()
        except Exception:
            pass


def _layout_backend_available() -> bool:
    try:
        import pymupdf4llm  # noqa: F401

        try:
            import pymupdf  # noqa: F401
        except ImportError:
            import fitz  # noqa: F401
        return True
    except ImportError:
        return False


def parse_pdf(
    path: Path, settings: Settings, warnings: list[str], sink: Any = None, vision: Any = None
) -> Iterator[Segment]:
    mode = settings.pdf_layout_parser.lower()
    if mode in ("auto", "pymupdf4llm") and _layout_backend_available():
        return _parse_pdf_layout(path, settings, warnings, vision)
    if mode == "pymupdf4llm":
        warnings.append("pymupdf4llm is not installed; used the basic PDF parser (tables are not preserved).")
    return _parse_pdf_pypdf(path, settings, warnings)


def _ocr_unavailable_note(warnings: list[str], pages: int) -> None:
    warnings.append(
        f"{pages} page(s) had almost no text and OCR is not available "
        "(install Tesseract + `pip install -r requirements-ocr.txt`)."
    )


def _parse_pdf_layout(
    path: Path, settings: Settings, warnings: list[str], vision: Any
) -> Iterator[Segment]:
    """PyMuPDF4LLM: Markdown per page with tables intact, headings, figure captions."""
    import pymupdf4llm

    try:
        import pymupdf
    except ImportError:  # older PyMuPDF
        import fitz as pymupdf  # type: ignore[no-redef]

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:
        raise ParseError(f"Could not open PDF (corrupt or unsupported): {exc}") from exc
    try:
        if doc.needs_pass and not doc.authenticate(""):
            raise ParseError("The PDF is password-protected. Remove the password and re-upload.")
        total = doc.page_count
        if total == 0:
            raise ParseError("The PDF has no pages.")
        limit = min(total, settings.max_pdf_pages)
        if total > limit:
            warnings.append(f"PDF has {total} pages; only the first {limit} were indexed (MAX_PDF_PAGES).")

        sample = [doc[i].get_text() or "" for i in sample_page_indices(limit)]
        running = detect_running_lines(sample, settings.boilerplate_page_ratio)

        ocr_ok = settings.pdf_ocr_enabled and tesseract_ready()
        ocr_pages = ocr_missing = vision_used = produced_pages = 0
        section = ""
        for i in range(limit):
            page = doc[i]
            plain = page.get_text() or ""
            ocr_used = False
            md = ""
            if len(plain.strip()) < settings.ocr_min_chars:
                if ocr_ok and ocr_pages < settings.ocr_max_pages:
                    try:
                        pix = page.get_pixmap(dpi=200)
                        from PIL import Image

                        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        text = ocr_pil_image(img, settings.ocr_languages).strip()
                        ocr_pages += 1
                        if len(text) > len(plain.strip()):
                            md, ocr_used = text, True
                    except Exception:
                        md = ""
                elif not ocr_ok:
                    ocr_missing += 1
            if not md:
                try:
                    chunks = pymupdf4llm.to_markdown(doc, pages=[i], page_chunks=True, show_progress=False)
                    md = chunks[0]["text"] if chunks else ""
                except TypeError:
                    chunks = pymupdf4llm.to_markdown(doc, pages=[i], page_chunks=True)
                    md = chunks[0]["text"] if chunks else ""
                except Exception:
                    md = plain
            md = strip_running_lines(md, running)
            extra = {"ocr_used": True} if ocr_used else {}
            segs, section = split_markdown(md, i + 1, section, extra)
            if vision is not None and vision_used < settings.vision_max_images:
                for seg in _vision_segments(page, i + 1, section, vision, settings.vision_max_images - vision_used):
                    vision_used += 1
                    segs.append(seg)
            for k, seg in enumerate(segs):
                seg.text = clean_text(seg.text) if seg.kind == "text" else seg.text.strip()
                seg.progress = (i + 1) / limit if k == len(segs) - 1 else None
                if seg.text:
                    produced_pages += 1
                    yield seg
        if produced_pages == 0:
            raise ParseError(
                "No extractable text found - the PDF looks like scanned images. "
                "Install Tesseract for automatic OCR, or run 'ocrmypdf' and re-upload."
            )
        if ocr_pages:
            warnings.append(f"OCR was used on {ocr_pages} page(s); text may contain recognition errors.")
        if ocr_missing:
            _ocr_unavailable_note(warnings, ocr_missing)
        if vision_used:
            warnings.append(f"Gemini Vision described {vision_used} figure(s)/table image(s).")
    finally:
        doc.close()


def _vision_segments(page: Any, page_no: int, section: str, vision: Any, budget: int) -> list[Segment]:
    """Crop each sizeable embedded image and let Gemini Vision describe it (or transcribe a table image)."""
    out: list[Segment] = []
    try:
        images = page.get_images(full=True)
    except Exception:
        return out
    for img in images:
        if len(out) >= budget:
            break
        try:
            bbox = page.get_image_bbox(img)
            if bbox.width < 100 or bbox.height < 80:
                continue  # icons / logos
            png = page.get_pixmap(clip=bbox, dpi=150).tobytes("png")
        except Exception:
            continue
        text = vision.describe(png, hint=section)
        if not text:
            continue
        kind = "table" if text.lstrip().startswith("|") else "figure"
        label = "Table image" if kind == "table" else "Figure"
        out.append(Segment(f"[{label} on page {page_no}, described by vision model]\n{text}", page=page_no,
                           section=section, kind=kind, extra={"vision_used": True}))
    return out


def _parse_pdf_pypdf(path: Path, settings: Settings, warnings: list[str]) -> Iterator[Segment]:
    """Fallback parser: plain text per page (no table structure)."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ParseError("PDF support requires the 'pypdf' package.") from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise ParseError(f"Could not open PDF (corrupt or unsupported): {exc}") from exc

    if reader.is_encrypted:
        try:
            ok = reader.decrypt("")
        except Exception:
            ok = 0
        if not ok:
            raise ParseError("The PDF is password-protected. Remove the password and re-upload.")

    try:
        total = len(reader.pages)
    except Exception as exc:
        raise ParseError(f"Could not read PDF pages: {exc}") from exc
    if total == 0:
        raise ParseError("The PDF has no pages.")

    limit = min(total, settings.max_pdf_pages)
    if total > limit:
        warnings.append(f"PDF has {total} pages; only the first {limit} were indexed (MAX_PDF_PAGES).")

    def page_text(i: int) -> str:
        try:
            return reader.pages[i].extract_text() or ""
        except Exception:
            return ""

    sample = {i: page_text(i) for i in sample_page_indices(limit)}
    running = detect_running_lines(list(sample.values()), settings.boilerplate_page_ratio)

    ocr = _PdfOcr(path, settings) if settings.pdf_ocr_enabled else None
    empty = failed = missing_ocr = 0
    produced = False
    for i in range(limit):
        raw = sample[i] if i in sample else page_text(i)
        text = clean_text(strip_running_lines(raw, running))
        ocr_used = False
        if len(text) < settings.ocr_min_chars:
            if ocr is not None and ocr.available:
                ocr_text = clean_text(ocr.page_text(i))
                if len(ocr_text) > len(text):
                    text, ocr_used = ocr_text, True
            elif settings.pdf_ocr_enabled:
                missing_ocr += 1
        if text:
            produced = True
            yield Segment(text, page=i + 1, kind="text", progress=(i + 1) / limit,
                          extra={"ocr_used": True} if ocr_used else {})
        else:
            empty += 1

    if ocr is not None:
        ocr.close()
        if ocr.pages_done:
            warnings.append(f"OCR was used on {ocr.pages_done} scanned page(s); text may contain recognition errors.")
    if missing_ocr:
        _ocr_unavailable_note(warnings, missing_ocr)
    if not produced:
        raise ParseError(
            "No extractable text found - the PDF looks like scanned images. "
            "Install Tesseract for automatic OCR (PDF_OCR_ENABLED=true) or run 'ocrmypdf' and re-upload."
        )
    if failed:
        warnings.append(f"{failed} page(s) could not be read.")
    if empty and empty / limit > 0.3:
        warnings.append(f"{empty} of {limit} pages had no extractable text (images/scans were skipped).")


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------
def rows_to_markdown(rows: list[list[str]]) -> str:
    """Render table rows as a GitHub-flavoured Markdown table (first row = header)."""
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [[c.replace("|", "/").replace("\n", " ").strip() for c in r] + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join(lines)


def split_large_table(md: str, max_chars: int) -> list[str]:
    """Keep a table whole; only if it exceeds ``max_chars`` split by rows, repeating the header."""
    if len(md) <= max_chars:
        return [md]
    lines = md.splitlines()
    head, body = lines[:2], lines[2:]
    parts, cur, size = [], [], 0
    for ln in body:
        if cur and size + len(ln) > max_chars - sum(len(h) for h in head):
            parts.append("\n".join(head + cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        parts.append("\n".join(head + cur))
    return parts


def parse_docx(
    path: Path, settings: Settings, warnings: list[str], sink: Any = None, vision: Any = None
) -> Iterator[Segment]:
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise ParseError("DOCX support requires the 'python-docx' package.") from exc

    try:
        doc = Document(str(path))
    except Exception as exc:
        raise ParseError(f"Could not open DOCX (corrupt or not a Word file): {exc}") from exc

    heading = ""
    buf: list[str] = []
    buf_len = 0
    produced = False

    def flush() -> Segment | None:
        nonlocal buf, buf_len
        if not buf:
            return None
        seg = Segment("\n\n".join(buf), section=heading, kind="text")
        buf, buf_len = [], 0
        return seg

    children = list(doc.element.body.iterchildren())
    total = max(len(children), 1)
    for idx, child in enumerate(children):
        tag = child.tag.rsplit("}", 1)[-1]
        progress = (idx + 1) / total
        if tag == "p":
            para = Paragraph(child, doc)
            text = (para.text or "").strip()
            if not text:
                continue
            style = ""
            try:
                style = (para.style.name or "") if para.style is not None else ""
            except Exception:
                style = ""
            if style.startswith("Heading") or style == "Title":
                seg = flush()
                if seg:
                    produced = True
                    seg.progress = progress
                    yield seg
                heading = text[:150]
                buf.append(text)
                buf_len += len(text)
            elif style == "Caption" or re.match(r"(?i)^(figure|fig\.?|chart)\s*\d+", text):
                seg = flush()
                if seg:
                    produced = True
                    yield seg
                produced = True
                yield Segment(text, section=heading, kind="figure", progress=progress)
            else:
                buf.append(text)
                buf_len += len(text)
                if buf_len >= 4000:
                    seg = flush()
                    if seg:
                        produced = True
                        seg.progress = progress
                        yield seg
        elif tag == "tbl":
            seg = flush()
            if seg:
                produced = True
                yield seg
            try:
                table = Table(child, doc)
                rows = []
                for row in table.rows:
                    cells: list[str] = []
                    for cell in row.cells:
                        val = (cell.text or "").strip().replace("\n", " ")
                        if not cells or val != cells[-1]:  # collapse merged cells
                            cells.append(val)
                    rows.append(cells)
                md = rows_to_markdown(rows)
            except Exception:
                warnings.append("A table could not be read.")
                continue
            for part in split_large_table(md, settings.table_max_chars) if md else []:
                produced = True
                yield Segment(part, section=heading, kind="table", progress=progress)
    seg = flush()
    if seg:
        produced = True
        seg.progress = 1.0
        yield seg

    if vision is not None:
        used = 0
        try:
            for rel in doc.part.related_parts.values():
                if used >= settings.vision_max_images:
                    break
                if getattr(rel, "content_type", "").startswith("image/") and len(rel.blob) > 8000:
                    text = vision.describe(rel.blob, hint=heading)
                    if text:
                        used += 1
                        produced = True
                        kind = "table" if text.lstrip().startswith("|") else "figure"
                        yield Segment(f"[Embedded image, described by vision model]\n{text}", kind=kind,
                                      section=heading, extra={"vision_used": True})
        except Exception:
            warnings.append("Embedded images could not be processed.")
    if not produced:
        raise ParseError("The document contains no text.")


# --------------------------------------------------------------------------
# PPTX
# --------------------------------------------------------------------------
def parse_pptx(
    path: Path, settings: Settings, warnings: list[str], sink: Any = None, vision: Any = None
) -> Iterator[Segment]:
    try:
        from pptx import Presentation
    except ImportError as exc:  # pragma: no cover
        raise ParseError("PPTX support requires the 'python-pptx' package.") from exc
    try:
        prs = Presentation(str(path))
    except Exception as exc:
        raise ParseError(f"Could not open PPTX (corrupt or not a PowerPoint file): {exc}") from exc

    slides = list(prs.slides)
    if not slides:
        raise ParseError("The presentation has no slides.")
    produced = False
    used_vision = 0
    for n, slide in enumerate(slides, start=1):
        title = ""
        try:
            if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
                title = slide.shapes.title.text_frame.text.strip()[:150]
        except Exception:
            title = ""
        texts: list[str] = []
        tables: list[str] = []
        figures: list[Segment] = []
        for shape in slide.shapes:
            try:
                if getattr(shape, "has_table", False) and shape.has_table:
                    rows = [[c.text.strip() for c in r.cells] for r in shape.table.rows]
                    md = rows_to_markdown(rows)
                    if md:
                        tables.append(md)
                elif getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                    t = "\n".join(p.text for p in shape.text_frame.paragraphs if p.text.strip()).strip()
                    if t and t != title:
                        texts.append(t)
                elif shape.shape_type == 13:  # PICTURE
                    alt = ""
                    try:
                        alt = shape._element.xpath(".//p:cNvPr")[0].get("descr") or ""
                    except Exception:
                        alt = ""
                    desc = ""
                    if vision is not None and used_vision < settings.vision_max_images:
                        desc = vision.describe(shape.image.blob, hint=title)
                        used_vision += 1 if desc else 0
                    body = "\n".join(x for x in (alt.strip(), desc) if x)
                    if body:
                        figures.append(Segment(f"[Image on slide {n}]\n{body}", page=n, section=title, kind="figure",
                                               extra={"vision_used": True} if desc else {}))
            except Exception:
                continue
        notes = ""
        try:
            if slide.has_notes_slide:
                notes = slide.notes_slide.notes_text_frame.text.strip()
        except Exception:
            notes = ""
        body = "\n\n".join(([title] if title else []) + texts + ([f"Speaker notes: {notes}"] if notes else []))
        prog = n / len(slides)
        if body.strip():
            produced = True
            yield Segment(body, page=n, section=title, kind="text", progress=prog)
        for md in tables:
            for part in split_large_table(md, settings.table_max_chars):
                produced = True
                yield Segment(part, page=n, section=title, kind="table", progress=prog)
        for fig in figures:
            produced = True
            yield fig
    if not produced:
        raise ParseError("The presentation contains no text.")


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------
def parse_html(path: Path, settings: Settings, warnings: list[str], sink: Any = None, vision: Any = None) -> Iterator[Segment]:
    from html.parser import HTMLParser

    encoding = detect_encoding(path)
    raw = path.read_text(encoding=encoding, errors="replace")

    class Extractor(HTMLParser):
        SKIP = {"script", "style", "noscript", "template", "svg", "nav", "footer", "header", "aside", "form"}

        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.segments: list[Segment] = []
            self.section = ""
            self.buf: list[str] = []
            self.skip = 0
            self.heading_level: int | None = None
            self.heading_text: list[str] = []
            self.table: list[list[str]] | None = None
            self.row: list[str] | None = None
            self.cell: list[str] | None = None
            self.fig_cap: list[str] | None = None
            self.in_fig = 0

        def flush(self) -> None:
            text = re.sub(r"[ \t]+", " ", " ".join(self.buf)).strip()
            self.buf = []
            if text:
                self.segments.append(Segment(text, section=self.section, kind="text"))

        def handle_starttag(self, tag: str, attrs: list) -> None:
            if tag in self.SKIP:
                self.skip += 1
                return
            if self.skip:
                return
            if re.fullmatch(r"h[1-6]", tag):
                self.flush()
                self.heading_level, self.heading_text = int(tag[1]), []
            elif tag in ("p", "div", "section", "article", "li", "br", "ul", "ol"):
                self.buf.append("\n")
            elif tag == "table":
                self.flush()
                self.table = []
            elif tag == "tr" and self.table is not None:
                self.row = []
            elif tag in ("td", "th") and self.row is not None:
                self.cell = []
            elif tag == "figure":
                self.flush()
                self.in_fig += 1
                self.fig_cap = []
            elif tag == "img":
                alt = dict(attrs).get("alt") or ""
                if alt.strip():
                    self.segments.append(Segment(f"[Image] {alt.strip()}", section=self.section, kind="figure"))

        def handle_endtag(self, tag: str) -> None:
            if tag in self.SKIP:
                self.skip = max(0, self.skip - 1)
                return
            if self.skip:
                return
            if self.heading_level is not None and tag == f"h{self.heading_level}":
                text = " ".join("".join(self.heading_text).split())[:150]
                if text:
                    self.section = text
                    self.segments.append(Segment(text, section=text, kind="text"))
                self.heading_level = None
            elif tag in ("td", "th") and self.cell is not None and self.row is not None:
                self.row.append(" ".join("".join(self.cell).split()))
                self.cell = None
            elif tag == "tr" and self.row is not None and self.table is not None:
                self.table.append(self.row)
                self.row = None
            elif tag == "table" and self.table is not None:
                md = rows_to_markdown(self.table)
                self.table = None
                for part in split_large_table(md, settings.table_max_chars) if md else []:
                    self.segments.append(Segment(part, section=self.section, kind="table"))
            elif tag == "figure" and self.in_fig:
                self.in_fig -= 1
                cap = " ".join("".join(self.fig_cap or []).split())
                self.fig_cap = None
                if cap:
                    self.segments.append(Segment(f"Figure: {cap}", section=self.section, kind="figure"))
            elif tag in ("p", "div", "section", "article", "li"):
                self.buf.append("\n")

        def handle_data(self, data: str) -> None:
            if self.skip:
                return
            if self.heading_level is not None:
                self.heading_text.append(data)
            elif self.cell is not None:
                self.cell.append(data)
            elif self.fig_cap is not None:
                self.fig_cap.append(data)
            else:
                self.buf.append(data)

    ex = Extractor()
    try:
        ex.feed(raw)
        ex.close()
    except Exception as exc:
        raise ParseError(f"Could not parse the HTML file: {exc}") from exc
    ex.flush()
    segs = [s for s in ex.segments if s.text.strip()]
    if not segs:
        raise ParseError("The HTML file contains no readable text.")
    for i, seg in enumerate(segs):
        seg.progress = (i + 1) / len(segs)
        yield seg


# --------------------------------------------------------------------------
# CSV / TSV
# --------------------------------------------------------------------------
class _ColumnStats:
    __slots__ = ("nonempty", "numeric", "total", "minimum", "maximum", "distinct", "overflow")

    def __init__(self) -> None:
        self.nonempty = 0
        self.numeric = 0
        self.total = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.distinct: dict[str, int] = {}
        self.overflow = False

    def update(self, series: Any, pd: Any) -> None:
        values = series[series != ""]
        self.nonempty += int(len(values))
        if len(values) == 0:
            return
        nums = pd.to_numeric(values, errors="coerce").dropna()
        if len(nums):
            self.numeric += int(len(nums))
            self.total += float(nums.sum())
            self.minimum = min(self.minimum, float(nums.min()))
            self.maximum = max(self.maximum, float(nums.max()))
        if not self.overflow:
            for v, c in values.value_counts().head(60).items():
                self.distinct[str(v)] = self.distinct.get(str(v), 0) + int(c)
            if len(self.distinct) > 50:
                self.overflow = True

    @property
    def is_numeric(self) -> bool:
        return self.nonempty > 0 and self.numeric / self.nonempty >= 0.9

    def describe(self, name: str) -> str:
        if self.nonempty == 0:
            return f"- {name}: (empty)"
        if self.is_numeric:
            mean = self.total / self.numeric
            return (
                f"- {name}: numeric, min {self.minimum:g}, max {self.maximum:g}, "
                f"mean {mean:.4g}, sum {self.total:.6g}"
            )
        if not self.overflow:
            top = sorted(self.distinct.items(), key=lambda kv: -kv[1])[:8]
            vals = ", ".join(f"{k} ({c})" for k, c in top)
            return f"- {name}: text, {len(self.distinct)} distinct values: {vals}"
        sample = ", ".join(list(self.distinct)[:5])
        return f"- {name}: text, many distinct values, e.g. {sample}"


def _unique_columns(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, raw in enumerate(names):
        name = raw.strip() or f"column_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        out.append(name)
    return out


def _sniff_delimiter(path: Path, encoding: str, forced: str | None) -> str:
    if forced:
        return forced
    with open(path, encoding=encoding, errors="replace", newline="") as fh:
        sample = fh.read(65536)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def parse_csv(
    path: Path, settings: Settings, warnings: list[str], sink: Any = None
) -> Iterator[Segment]:
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ParseError("CSV support requires the 'pandas' package.") from exc

    encoding = detect_encoding(path)
    forced = "\t" if path.suffix.lower() == ".tsv" else None
    delimiter = _sniff_delimiter(path, encoding, forced)
    size = max(path.stat().st_size, 1)

    try:
        reader = pd.read_csv(
            path,
            sep=delimiter,
            encoding=encoding,
            dtype=str,
            keep_default_na=False,
            na_filter=False,
            chunksize=5000,
            on_bad_lines="skip",
            engine="c",
        )
    except pd.errors.EmptyDataError as exc:
        raise ParseError("The CSV file is empty.") from exc
    except Exception as exc:
        raise ParseError(f"Could not read CSV: {exc}") from exc

    columns: list[str] = []
    stats: dict[str, _ColumnStats] = {}
    batcher: RowBatcher | None = None
    row_no = 0
    truncated = False
    est_total_rows: float | None = None

    try:
        for chunk in reader:
            if not columns:
                columns = _unique_columns([str(c) for c in chunk.columns])
                chunk.columns = columns
                stats = {c: _ColumnStats() for c in columns}
                batcher = RowBatcher(columns, settings.chunk_size)
                if sink is not None:
                    sink.begin("", columns)
            chunk.columns = columns
            for col in columns:
                stats[col].update(chunk[col].astype(str).str.strip(), pd)
            if est_total_rows is None and len(chunk):
                sample_bytes = sum(len(str(v)) + 1 for v in chunk.iloc[0].tolist()) or 1
                est_total_rows = max(size / sample_bytes, len(chunk))
            assert batcher is not None
            if sink is not None:
                room = max(settings.max_rows_indexed - row_no, 0)
                if room:
                    sink.rows(chunk.iloc[:room].values.tolist())
            for values in chunk.itertuples(index=False, name=None):
                row_no += 1
                if row_no > settings.max_rows_indexed:
                    truncated = True
                    break
                seg = batcher.add(row_no, [str(v).strip() for v in values])
                if seg:
                    seg.progress = min(0.99, row_no / est_total_rows) if est_total_rows else None
                    yield seg
            if truncated:
                break
    except pd.errors.ParserError as exc:
        raise ParseError(f"Malformed CSV: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ParseError(f"CSV encoding problem: {exc}") from exc
    finally:
        reader.close()  # release the file handle (required on Windows)

    if not columns or row_no == 0:
        raise ParseError("The CSV file has a header but no data rows." if columns else "The CSV file is empty.")

    if sink is not None:
        sink.end()
    if batcher:
        last = batcher.flush()
        if last:
            yield last

    rows_done = min(row_no, settings.max_rows_indexed)
    if truncated:
        warnings.append(
            f"CSV has more than {settings.max_rows_indexed} rows; only the first "
            f"{settings.max_rows_indexed} were indexed (MAX_ROWS_INDEXED)."
        )
    lines = [
        f"Dataset summary for file {path.name}: {rows_done} rows"
        f"{' (truncated)' if truncated else ''} and {len(columns)} columns.",
        "Columns:",
        *[stats[c].describe(c) for c in columns],
    ]
    text = "\n".join(lines)
    if len(text) > 6000:
        text = text[:6000] + "\n..."
    yield Segment(text, section="dataset summary", kind="schema", progress=1.0)


# --------------------------------------------------------------------------
# XLSX
# --------------------------------------------------------------------------
def parse_xlsx(
    path: Path, settings: Settings, warnings: list[str], sink: Any = None
) -> Iterator[Segment]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:  # pragma: no cover
        raise ParseError("XLSX support requires the 'openpyxl' package.") from exc

    try:
        wb = load_workbook(str(path), read_only=True, data_only=True)
    except Exception as exc:
        raise ParseError(f"Could not open the Excel file: {exc}") from exc

    produced = False
    rows_used = 0
    try:
        sheets = list(wb.worksheets)
        for s_idx, ws in enumerate(sheets):
            columns: list[str] | None = None
            batcher: RowBatcher | None = None
            pending_rows = []
            sheet_rows = 0
            for r_idx, raw_row in enumerate(ws.iter_rows(values_only=True), start=1):
                values = [_fmt_value(v) for v in raw_row]
                if not any(values):
                    continue
                if columns is None:
                    columns = [v or f"column_{i + 1}" for i, v in enumerate(values)]
                    batcher = RowBatcher(columns, settings.chunk_size, label=f"sheet '{ws.title}'", sheet=ws.title)
                    if sink is not None:
                        sink.begin(ws.title, columns)
                    pending_rows: list[list[str]] = []
                    continue
                rows_used += 1
                sheet_rows += 1
                if rows_used > settings.max_rows_indexed:
                    warnings.append(
                        f"Workbook exceeds {settings.max_rows_indexed} rows; remaining rows skipped."
                    )
                    break
                assert batcher is not None
                padded = values + [""] * max(0, len(columns) - len(values))
                if sink is not None:
                    pending_rows.append(padded)
                    if len(pending_rows) >= 2000:
                        sink.rows(pending_rows)
                        pending_rows = []
                seg = batcher.add(r_idx, padded)
                if seg:
                    produced = True
                    seg.progress = (s_idx + 0.5) / len(sheets)
                    yield seg
            if sink is not None and columns is not None:
                sink.rows(pending_rows)
                sink.end()
            if batcher:
                last = batcher.flush()
                if last:
                    produced = True
                    last.progress = (s_idx + 1) / len(sheets)
                    yield last
            if rows_used > settings.max_rows_indexed:
                break
    finally:
        wb.close()
    if not produced:
        raise ParseError("The workbook contains no data rows.")


# --------------------------------------------------------------------------
# TXT / MD
# --------------------------------------------------------------------------
def parse_text(path: Path, settings: Settings, warnings: list[str]) -> Iterator[Segment]:
    encoding = detect_encoding(path)
    size = max(path.stat().st_size, 1)
    is_md = path.suffix.lower() in {".md", ".markdown"}
    section = ""
    buf: list[str] = []
    buf_len = 0
    read_bytes = 0
    produced = False

    def make(progress: float) -> Segment | None:
        nonlocal buf, buf_len
        text = clean_text("\n".join(buf)) if not is_md else "\n".join(buf).strip()
        buf, buf_len = [], 0
        if not text:
            return None
        return Segment(text, section=section, kind="text", progress=min(progress, 0.99))

    with open(path, encoding=encoding, errors="replace", newline=None) as fh:
        for line in fh:
            read_bytes += len(line.encode(encoding, errors="replace"))
            stripped = line.rstrip("\n")
            if is_md:
                m = re.match(r"^(#{1,6})\s+(.*\S)\s*$", stripped)
                if m:
                    seg = make(read_bytes / size)
                    if seg:
                        produced = True
                        yield seg
                    section = m.group(2)[:150]
            buf.append(stripped)
            buf_len += len(stripped) + 1
            if buf_len >= 6000 and not stripped.strip():  # break at blank lines
                seg = make(read_bytes / size)
                if seg:
                    produced = True
                    yield seg
            elif buf_len >= 12000:
                seg = make(read_bytes / size)
                if seg:
                    produced = True
                    yield seg
    seg = make(1.0)
    if seg:
        produced = True
        yield seg
    if not produced:
        raise ParseError("The text file is empty.")


# --------------------------------------------------------------------------
_PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".pptx": parse_pptx,
    ".html": parse_html,
    ".htm": parse_html,
    ".csv": parse_csv,
    ".tsv": parse_csv,
    ".xlsx": parse_xlsx,
    ".xlsm": parse_xlsx,
    ".txt": parse_text,
    ".log": parse_text,
    ".md": parse_text,
    ".markdown": parse_text,
}


def parse_file(
    path: Path, settings: Settings, warnings: list[str], sink: Any = None, vision: Any = None
) -> Iterator[Segment]:
    ext = path.suffix.lower()
    parser = _PARSERS.get(ext)
    if parser is None:
        raise ParseError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    if parser in (parse_csv, parse_xlsx):
        return parser(path, settings, warnings, sink)
    if parser in (parse_pdf, parse_docx, parse_pptx, parse_html):
        return parser(path, settings, warnings, sink, vision)
    return parser(path, settings, warnings)
