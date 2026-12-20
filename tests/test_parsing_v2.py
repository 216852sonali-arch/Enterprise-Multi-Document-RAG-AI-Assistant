import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.ingestion.chunking import chunk_segments
from enterprise_rag.ingestion.layout import detect_running_lines, split_markdown, strip_running_lines
from enterprise_rag.ingestion.parsers import ParseError, Segment, parse_file, rows_to_markdown, split_large_table
from enterprise_rag.retrieval.embeddings import EmbeddingError, GeminiEmbedder
from enterprise_rag.vision import GeminiVision

from helpers import SAMPLE, make_settings

BASE = {"doc_id": "D", "owner_id": 1, "filename": "f.pdf", "file_type": "pdf", "doc_day": 20260101}


def png_bytes(size=(400, 300)):
    from PIL import Image

    img = Image.effect_noise(size, 80).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


class FakeResp:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._p, self.text = status, payload or {}, text

    def json(self):
        return self._p


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.s = make_settings()

    def parse(self, path, **kw):
        w: list[str] = []
        return list(parse_file(path, self.s, w, **kw)), w

    def test_pptx_slides_tables_notes(self):
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        s1 = prs.slides.add_slide(prs.slide_layouts[1])
        s1.shapes.title.text = "Quarterly Plan"
        s1.placeholders[1].text = "Launch the mobile app in Q1"
        s1.notes_slide.notes_text_frame.text = "Mention the vendor risk"
        s2 = prs.slides.add_slide(prs.slide_layouts[5])
        s2.shapes.title.text = "Budget"
        tbl = s2.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
        tbl.cell(0, 0).text, tbl.cell(0, 1).text, tbl.cell(1, 0).text, tbl.cell(1, 1).text = "Item", "Cost", "Mobile", "40000"
        p = self.tmp / "deck.pptx"
        prs.save(str(p))
        segs, _ = self.parse(p)
        text = next(s for s in segs if s.page == 1 and s.kind == "text")
        self.assertIn("mobile app", text.text)
        self.assertIn("Speaker notes: Mention the vendor risk", text.text)
        self.assertEqual(text.section, "Quarterly Plan")
        table = next(s for s in segs if s.kind == "table")
        self.assertEqual(table.page, 2)
        self.assertIn("| Mobile | 40000 |", table.text)

    def test_pptx_picture_described_by_vision(self):
        from pptx import Presentation
        from pptx.util import Inches

        prs = Presentation()
        sl = prs.slides.add_slide(prs.slide_layouts[5])
        sl.shapes.title.text = "Chart"
        img = self.tmp / "c.png"
        img.write_bytes(png_bytes())
        sl.shapes.add_picture(str(img), Inches(1), Inches(2))
        p = self.tmp / "pic.pptx"
        prs.save(str(p))

        class V:
            def describe(self, png, hint=""):
                return "Bar chart of revenue 2023-2025"

        segs, _ = self.parse(p, vision=V())
        fig = next(s for s in segs if s.kind == "figure")
        self.assertTrue(fig.extra["vision_used"])
        self.assertIn("Bar chart", fig.text)

    def test_html_headings_tables_figures_and_noise_removed(self):
        html = """<html><head><style>.x{}</style><script>var secret=1</script></head><body>
        <nav>Home | About</nav><h1>Annual Report</h1><p>Revenue grew strongly.</p>
        <h2>Metrics</h2><table><tr><th>Year</th><th>Revenue</th></tr><tr><td>2024</td><td>57.4</td></tr></table>
        <figure><img src="a.png" alt="chart"><figcaption>Figure 1: Revenue trend</figcaption></figure></body></html>"""
        p = self.tmp / "r.html"
        p.write_text(html)
        segs, _ = self.parse(p)
        joined = " ".join(s.text for s in segs)
        self.assertNotIn("secret", joined)
        self.assertNotIn("Home | About", joined)
        table = next(s for s in segs if s.kind == "table")
        self.assertIn("| 2024 | 57.4 |", table.text)
        self.assertEqual(table.section, "Metrics")
        self.assertTrue(any(s.kind == "figure" and "Revenue trend" in s.text for s in segs))

    def test_docx_tables_become_markdown_and_captions_figures(self):
        from docx import Document

        d = Document()
        d.add_heading("Benefits", 1)
        t = d.add_table(rows=2, cols=2)
        t.cell(0, 0).text, t.cell(0, 1).text, t.cell(1, 0).text, t.cell(1, 1).text = "Plan", "Leave", "Standard", "25 days"
        d.add_paragraph("Figure 1: Leave by plan")
        p = self.tmp / "b.docx"
        d.save(str(p))
        segs, _ = self.parse(p)
        table = next(s for s in segs if s.kind == "table")
        self.assertEqual(table.text.splitlines()[:2], ["| Plan | Leave |", "| --- | --- |"])
        self.assertTrue(any(s.kind == "figure" and "Leave by plan" in s.text for s in segs))

    def test_docx_embedded_image_goes_through_vision(self):
        from docx import Document

        d = Document()
        d.add_paragraph("Intro paragraph with enough words to be indexed properly.")
        img = self.tmp / "i.png"
        img.write_bytes(png_bytes())
        d.add_picture(str(img))
        p = self.tmp / "v.docx"
        d.save(str(p))

        class V:
            def describe(self, png, hint=""):
                return "| Region | Sales |\n| --- | --- |\n| North | 10 |"

        segs, _ = self.parse(p, vision=V())
        tab = [s for s in segs if s.extra.get("vision_used")]
        self.assertTrue(tab and tab[0].kind == "table")  # a table image is indexed as a table

    def test_xlsx_sheet_and_cell_range_metadata(self):
        segs, _ = self.parse(SAMPLE / "staff.xlsx")
        self.assertEqual(segs[0].extra["sheet"], "Staff")
        self.assertRegex(segs[0].extra["cell_range"], r"^A\d+:C\d+$")
        chunks = list(chunk_segments(segs, self.s, BASE))
        self.assertEqual(chunks[0].metadata["sheet"], "Staff")
        self.assertTrue(chunks[0].metadata["cell_range"].startswith("A"))
        self.assertEqual(chunks[0].metadata["element_type"], "table")

    def test_unsupported_and_corrupt_new_formats(self):
        bad = self.tmp / "x.pptx"
        bad.write_bytes(b"nope")
        with self.assertRaises(ParseError):
            list(parse_file(bad, self.s, []))
        empty = self.tmp / "e.html"
        empty.write_text("<html><body><script>x</script></body></html>")
        with self.assertRaises(ParseError):
            list(parse_file(empty, self.s, []))


class HeaderFooterTests(unittest.TestCase):
    def test_60_percent_rule(self):
        pages = [f"ACME Report\nPage {i} of 10\nBody {i} unique text here\nSecret footer" for i in range(10)]
        for i in (0, 1, 2, 3):  # footer only on 6 of 10 pages -> exactly 60 %
            pages[i] = pages[i].replace("Secret footer", "different closing line")
        running = detect_running_lines(pages, 0.60)
        self.assertIn("secret footer", running)  # 6/10 >= 60 %
        self.assertIn("page # of #", running)
        pages2 = [p.replace("Secret footer", "other footer %d" % i) for i, p in enumerate(pages)]
        for i in range(5):
            pages2[i] = pages2[i].replace("other footer %d" % i, "Secret footer")
        self.assertNotIn("secret footer", detect_running_lines(pages2, 0.60))  # only 50 %

    def test_pypdf_path_strips_running_lines(self):
        s = make_settings(pdf_layout_parser="pypdf")
        segs = list(parse_file(SAMPLE / "acme_financials.pdf", s, []))
        text = " ".join(x.text for x in segs)
        self.assertNotIn("Confidential", text)
        self.assertNotIn("Annual Financial Report", text)
        self.assertIn("69.1 million", text)

    def test_strip_only_touches_page_edges(self):
        running = {"total"}
        text = "Total\nbody line one\nbody line two\nTotal\nbody line three\nbody four\nTotal"
        out = strip_running_lines(text, running).splitlines()
        self.assertEqual(out.count("Total"), 1)  # the middle occurrence is body content and stays


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settings(chunk_min_tokens=400, chunk_max_tokens=600, chunk_size=1000)

    def test_prose_token_window_and_overlap(self):
        text = " ".join(f"Sentence {i} explains topic {i % 7} in some detail." for i in range(700))
        chunks = list(chunk_segments([Segment(text, page=1)], self.s, BASE))
        sizes = [len(c.text) for c in chunks[:-1]]
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(1400 <= n <= 2400 for n in sizes), sizes)  # ~400-600 tokens (4 chars/token)
        tail = set(chunks[0].text.split()[-30:])
        self.assertTrue(tail & set(chunks[1].text.split()[:60]))  # ~15 % overlap

    def test_small_neighbours_merge_within_section_only(self):
        segs = [Segment("A short paragraph about one thing that is long enough.", page=1, section="S1"),
                Segment("Another short paragraph continuing the same section nicely.", page=2, section="S1"),
                Segment("A paragraph that belongs to a different section entirely.", page=2, section="S2")]
        chunks = list(chunk_segments(segs, self.s, BASE))
        self.assertEqual(len(chunks), 2)
        self.assertEqual((chunks[0].metadata["page"], chunks[0].metadata["page_end"]), (1, 2))

    def test_tables_stay_whole_and_big_tables_repeat_header(self):
        rows = [["Metric", "FY2023", "FY2024"]] + [[f"Line {i}", str(i * 3), str(i * 7)] for i in range(60)]
        md = rows_to_markdown(rows)
        self.assertLess(len(md), 8000)
        chunks = list(chunk_segments([Segment(md, page=4, kind="table")], self.s, BASE))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["element_type"], "table")
        self.assertEqual(chunks[0].text, md)
        big = rows_to_markdown([["Metric", "Value"]] + [[f"Row {i} " + "x" * 120, str(i)] for i in range(120)])
        parts = split_large_table(big, 4000)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(p.startswith("| Metric | Value |\n| --- | --- |") for p in parts))

    def test_figures_keep_caption_and_vision_flag(self):
        seg = Segment("Figure 2: Quarterly revenue\n[Figure on page 3, described by vision model]\nBar chart ...",
                      page=3, kind="figure", extra={"vision_used": True})
        ch = list(chunk_segments([seg], self.s, BASE))[0]
        self.assertEqual((ch.metadata["element_type"], ch.metadata["vision_used"]), ("figure", True))
        self.assertIn("Quarterly revenue", ch.text)

    def test_markdown_splitter_separates_elements(self):
        md = "# Highlights\nGrowth was strong.\n\nTable 1. Metrics\n| A | B |\n|---|---|\n| 1 | 2 |\n\nFigure 2: Trend\n![](x.png)\n\nClosing words here."
        segs, section = split_markdown(md, 5)
        self.assertEqual([s.kind for s in segs], ["text", "table", "figure", "text"])
        self.assertTrue(segs[1].text.startswith("Table 1. Metrics"))
        self.assertEqual(section, "Highlights")


@unittest.skipUnless(shutil.which("tesseract"), "tesseract not installed")
class OcrFallbackTests(unittest.TestCase):
    def test_low_text_pages_are_ocred_and_tagged(self):
        from PIL import Image, ImageDraw, ImageFont

        img = Image.new("RGB", (1400, 300), "white")
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 56)
        except OSError:
            font = ImageFont.load_default()
        ImageDraw.Draw(img).text((40, 100), "Scanned invoice total is 4500 dollars", fill="black", font=font)
        p = Path(tempfile.mkdtemp()) / "scan.pdf"
        img.save(str(p), "PDF")
        s = make_settings(pdf_ocr_enabled=True, pdf_layout_parser="pypdf", ocr_min_chars=50)
        w: list[str] = []
        segs = list(parse_file(p, s, w))
        self.assertIn("4500", segs[0].text)
        self.assertTrue(segs[0].extra["ocr_used"])
        chunk = list(chunk_segments(segs, s, BASE))[0]
        self.assertTrue(chunk.metadata["ocr_used"])
        self.assertTrue(any("OCR was used" in x for x in w))


class GeminiEmbedderTests(unittest.TestCase):
    def make(self, responses, dim=8):
        calls = []

        def post(url, headers, json, timeout):
            calls.append((url, headers, json))
            r = responses.pop(0) if len(responses) > 1 else responses[0]
            return r(json) if callable(r) else r

        return GeminiEmbedder("KEY", "https://g.example/v1beta", "gemini-embedding-001", dim, post=post, sleep=lambda s: None), calls

    @staticmethod
    def ok(req):
        n = len(req["requests"])
        return FakeResp(200, {"embeddings": [{"values": [3.0, 4.0] + [0.0] * 6} for _ in range(n)]})

    def test_batches_normalises_and_sets_task_types(self):
        emb, calls = self.make([self.ok])
        vecs = emb.embed_documents([f"t{i}" for i in range(130)])
        self.assertEqual(len(vecs), 130)
        self.assertAlmostEqual(sum(x * x for x in vecs[0]), 1.0, places=5)
        self.assertEqual(len(calls), 3)  # 64 + 64 + 2
        body = calls[0][2]["requests"][0]
        self.assertEqual((body["taskType"], body["outputDimensionality"]), ("RETRIEVAL_DOCUMENT", 8))
        self.assertEqual(calls[0][1]["x-goog-api-key"], "KEY")
        emb.embed_query("hello")
        self.assertEqual(calls[-1][2]["requests"][0]["taskType"], "RETRIEVAL_QUERY")
        n = len(calls)
        emb.embed_query("hello")
        self.assertEqual(len(calls), n)  # cached
        self.assertEqual(emb.name, "gemini8")

    def test_retries_rate_limit_then_succeeds_but_not_client_errors(self):
        emb, calls = self.make([FakeResp(429, text="slow down"), FakeResp(503), self.ok])
        self.assertEqual(len(emb.embed_documents(["a"])), 1)
        self.assertEqual(len(calls), 3)
        emb, calls = self.make([FakeResp(400, text="bad request")])
        with self.assertRaises(EmbeddingError) as e:
            emb.embed_documents(["a"])
        self.assertEqual(len(calls), 1)
        self.assertIn("400", str(e.exception))
        with self.assertRaises(EmbeddingError):
            GeminiEmbedder("", "u", "m")

    def test_vision_client_parses_reply_and_never_raises(self):
        ok = lambda url, headers, json, timeout: FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "A bar chart"}]}}]})  # noqa: E731
        self.assertEqual(GeminiVision("K", "https://g/v1", "m", post=ok).describe(b"png"), "A bar chart")
        for bad in (lambda *a, **k: FakeResp(500, text="err"), lambda *a, **k: (_ for _ in ()).throw(OSError("net"))):
            self.assertEqual(GeminiVision("K", "https://g/v1", "m", post=bad).describe(b"png"), "")


class OpsTests(unittest.TestCase):
    def test_readiness_report_shape(self):
        from helpers import make_services

        svc = make_services()
        try:
            rep = svc.readiness()
            self.assertTrue(rep["ready"])
            self.assertEqual(rep["components"]["chroma"]["status"], "ok")
            self.assertEqual(rep["components"]["redis"]["status"], "not_configured")
            self.assertEqual(rep["components"]["gemini"]["status"], "not_configured")
            svc.store.ping = lambda: False  # chroma down -> not ready (HTTP 503)
            self.assertFalse(svc.readiness()["ready"])
        finally:
            svc.close()

    def test_queue_style_dispatch_leaves_job_queued_until_a_worker_runs_it(self):
        from helpers import ingest_path_with_dispatcher

        ingest_path_with_dispatcher(self)

    def test_golden_gate_regression_runs_clean(self):
        """The same check CI runs: heuristic end-to-end gate on eval/golden_set.jsonl must pass."""
        root = Path(__file__).resolve().parents[1]
        env = {**os.environ, "EMBEDDING_BACKEND": "hash", "VECTOR_BACKEND": "memory", "RERANKER_ENABLED": "false",
               "LLM_PROVIDER": "extractive", "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
               "GEMINI_API_KEY": "", "REDIS_URL": "", "MLFLOW_ENABLED": "false"}
        out = subprocess.run([sys.executable, "scripts/evaluate.py", "--metrics", "heuristic", "--no-mlflow",
                              "--report", str(Path(tempfile.mkdtemp()) / "r.json")],
                             cwd=root, env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stdout[-800:] + out.stderr[-800:])
        self.assertIn("GATE: PASS", out.stdout)


if __name__ == "__main__":
    unittest.main()
