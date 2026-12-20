import shutil
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.ingestion.parsers import ParseError, parse_file

from helpers import make_settings

try:
    import pypdfium2  # noqa: F401
    import pytesseract  # noqa: F401
    from PIL import Image, ImageDraw, ImageFont
    HAVE = shutil.which("tesseract") is not None
except Exception:  # pragma: no cover
    HAVE = False


def scanned_pdf(path: Path, text: str) -> None:
    img = Image.new("RGB", (1400, 400), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 56)
    except OSError:
        font = ImageFont.load_default()
    d.text((40, 150), text, fill="black", font=font)
    img.save(str(path), "PDF")


@unittest.skipUnless(HAVE, "tesseract/pytesseract/pypdfium2 not available")
class OcrTests(unittest.TestCase):
    def test_scanned_pdf_rejected_without_ocr_and_read_with_ocr(self):
        p = Path(tempfile.mkdtemp()) / "scan.pdf"
        scanned_pdf(p, "Invoice total payable is 4500 dollars")
        with self.assertRaises(ParseError) as e:
            list(parse_file(p, make_settings(pdf_ocr_enabled=False), []))
        self.assertIn("PDF_OCR_ENABLED", str(e.exception))
        w: list[str] = []
        segs = list(parse_file(p, make_settings(pdf_ocr_enabled=True), w))
        self.assertIn("4500", segs[0].text)
        self.assertTrue(any("OCR was used" in x for x in w))


class OcrUnavailableTests(unittest.TestCase):
    def test_graceful_when_ocr_missing(self):
        # A plain text-less PDF with OCR requested but tooling absent must still fail cleanly.
        p = Path(tempfile.mkdtemp()) / "x.pdf"
        p.write_bytes(b"%PDF-1.4\n%%EOF")
        with self.assertRaises(ParseError):
            list(parse_file(p, make_settings(pdf_ocr_enabled=True), []))


if __name__ == "__main__":
    unittest.main()
