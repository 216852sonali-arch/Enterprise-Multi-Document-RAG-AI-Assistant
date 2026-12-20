import tempfile
import unittest
from pathlib import Path

from enterprise_rag.agent.prompts import decompose, is_summary_request, looks_dependent
from enterprise_rag.cache import TTLCache
from enterprise_rag.config import Settings
from enterprise_rag.ingestion.chunking import chunk_segments
from enterprise_rag.ingestion.parsers import ParseError, Segment, clean_text, parse_file
from enterprise_rag.llm.extractive import compose_extractive_answer
from enterprise_rag.retrieval.bm25 import BM25Index, tokenize
from enterprise_rag.retrieval.hybrid import reciprocal_rank_fusion
from enterprise_rag.security import (
    LoginThrottle, SlidingWindowLimiter, TokenError, create_access_token,
    decode_access_token, hash_password, verify_password,
)

from helpers import make_settings, write_sample_files


class SecurityTests(unittest.TestCase):
    def test_password_roundtrip(self):
        h = hash_password("correct horse")
        self.assertTrue(verify_password("correct horse", h))
        self.assertFalse(verify_password("wrong", h))
        self.assertFalse(verify_password("x", "garbage"))

    def test_jwt(self):
        tok, exp = create_access_token(7, "bob", "s" * 40, "HS256", 5)
        self.assertEqual(decode_access_token(tok, "s" * 40, "HS256"), 7)
        with self.assertRaises(TokenError):
            decode_access_token(tok, "other" * 10, "HS256")
        with self.assertRaises(TokenError):
            decode_access_token("not.a.token", "s" * 40, "HS256")
        expired, _ = create_access_token(7, "bob", "s" * 40, "HS256", -1)
        with self.assertRaises(TokenError):
            decode_access_token(expired, "s" * 40, "HS256")

    def test_limiters(self):
        lim = SlidingWindowLimiter(2, 60)
        self.assertTrue(lim.allow("a") and lim.allow("a"))
        self.assertFalse(lim.allow("a"))
        th = LoginThrottle(2, 60)
        th.record_failure("k"); th.record_failure("k")
        self.assertTrue(th.blocked("k"))
        th.reset("k")
        self.assertFalse(th.blocked("k"))


class SettingsTests(unittest.TestCase):
    def test_env_override(self):
        import os
        os.environ["CHUNK_SIZE"] = "777"
        os.environ["RERANKER_ENABLED"] = "false"
        try:
            s = Settings.from_env()
            self.assertEqual(s.chunk_size, 777)
            self.assertFalse(s.reranker_enabled)
        finally:
            del os.environ["CHUNK_SIZE"], os.environ["RERANKER_ENABLED"]

    def test_jwt_secret_persisted(self):
        d = tempfile.mkdtemp()
        s = Settings(data_dir=d)
        self.assertEqual(s.resolved_jwt_secret(), s.resolved_jwt_secret())


class TextTests(unittest.TestCase):
    def test_clean_text(self):
        t = clean_text("The quick brown\nfox jumps over the\nlazy dog.\n\nNext para-\ngraph here.")
        self.assertIn("quick brown fox jumps over the lazy dog.", t)
        self.assertIn("paragraph", t)

    def test_tokenize_stopwords(self):
        self.assertEqual(tokenize("What is the total_revenue in 2024?"), ["total", "revenue", "2024"])

    def test_bm25(self):
        idx = BM25Index()
        idx.add("c1", "d1", "remote work policy three days per week")
        idx.add("c2", "d1", "expense reimbursement meals travel")
        idx.add("c3", "d2", "encryption passwords security")
        self.assertEqual(idx.search("remote work", 3)[0][0], "c1")
        self.assertEqual(idx.search("passwords", 3, {"d2"})[0][0], "c3")
        self.assertEqual(idx.search("passwords", 3, {"d1"}), [])
        idx.remove_document("d1")
        self.assertEqual(idx.search("remote", 3), [])
        idx.add("c3", "d2", "something else entirely")  # re-add replaces
        self.assertEqual(len(idx), 1)

    def test_rrf(self):
        f = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
        self.assertGreater(f["a"], f["c"])
        self.assertAlmostEqual(f["a"], f["b"])

    def test_planner(self):
        self.assertEqual(decompose("What is the leave policy?"), ["What is the leave policy?"])
        parts = decompose("Compare the remote work policy and the expense policy")
        self.assertEqual(len(parts), 3)
        self.assertIn("the remote work policy", parts)
        self.assertEqual(len(decompose("Who is the CEO? What is the revenue?")), 2)
        self.assertTrue(is_summary_request("Please summarize the document"))
        self.assertTrue(looks_dependent("and what about its price?"))
        self.assertFalse(looks_dependent("What is the total revenue for the northern region in 2024?"))

    def test_extractive(self):
        ans = compose_extractive_answer(
            "meal reimbursement limit",
            ["Meals during travel are reimbursed up to 60 dollars per day. Other text here is unrelated stuff."],
        )
        self.assertIn("60 dollars", ans)
        self.assertIn("[1]", ans)

    def test_cache(self):
        c = TTLCache(2, 100)
        c.put("a", 1); c.put("b", 2); c.put("c", 3)
        self.assertIsNone(c.get("a"))
        self.assertEqual(c.get("c"), 3)
        self.assertIsNone(TTLCache(2, -1).get("x"))


class ParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.files = write_sample_files(cls.tmp)
        cls.s = make_settings()

    def segs(self, key):
        w: list[str] = []
        return list(parse_file(self.files[key], self.s, w)), w

    def test_pdf_pages(self):
        segs, _ = self.segs("pdf")
        self.assertEqual([s.page for s in segs], [1, 2, 3])
        self.assertIn("Remote Work", segs[0].text)

    def test_docx_sections_and_tables(self):
        segs, _ = self.segs("docx")
        self.assertTrue(any(s.section == "Benefits" for s in segs))
        self.assertTrue(any(s.kind == "table" and "25 days" in s.text for s in segs))

    def test_csv_rows_and_summary(self):
        segs, _ = self.segs("csv")
        kinds = [s.kind for s in segs]
        self.assertIn("rows", kinds)
        summary = next(s for s in segs if s.kind == "schema")
        self.assertIn("300 rows", summary.text)
        self.assertIn("revenue: numeric, min 100, max 399", summary.text)
        self.assertIn("region: text", summary.text)

    def test_xlsx(self):
        segs, _ = self.segs("xlsx")
        self.assertIn("department: Engineering", segs[0].text)

    def test_markdown_sections(self):
        segs, _ = self.segs("md")
        self.assertTrue(any(s.section == "Risks" for s in segs))

    def test_errors(self):
        bad = self.tmp / "bad.pdf"
        bad.write_bytes(b"not a pdf at all")
        with self.assertRaises(ParseError):
            list(parse_file(bad, self.s, []))
        empty = self.tmp / "empty.csv"
        empty.write_text("")
        with self.assertRaises(ParseError):
            list(parse_file(empty, self.s, []))
        odd = self.tmp / "x.exe"
        odd.write_bytes(b"x")
        with self.assertRaises(ParseError):
            parse_file(odd, self.s, [])

    def test_csv_latin1_and_semicolon(self):
        p = self.tmp / "euro.csv"
        p.write_bytes("nom;prix\ncafé;3,5\nthé;4,0\n".encode("latin-1"))
        segs = list(parse_file(p, self.s, []))
        self.assertIn("café", segs[0].text)

    def test_csv_row_limit_warning(self):
        s = make_settings(max_rows_indexed=50)
        w: list[str] = []
        list(parse_file(self.files["csv"], s, w))
        self.assertTrue(any("first 50" in x for x in w))

    def test_chunking_metadata(self):
        segs, _ = self.segs("pdf")
        chunks = list(chunk_segments(segs, self.s, {"doc_id": "D", "owner_id": 1, "filename": "policy.pdf", "file_type": "pdf"}))
        self.assertTrue(all(c.id.startswith("D:") for c in chunks))
        self.assertEqual(len({c.id for c in chunks}), len(chunks))
        self.assertTrue(all(c.metadata["page"] in (1, 2, 3) for c in chunks))

    def test_long_text_split_with_overlap(self):
        text = " ".join(f"Sentence number {i} talks about topic {i % 5}." for i in range(200))
        chunks = list(chunk_segments([Segment(text, page=1)], self.s, {"doc_id": "X", "owner_id": 1, "filename": "f", "file_type": "txt"}))
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c.text) <= int(self.s.chunk_size * 1.4) for c in chunks))


if __name__ == "__main__":
    unittest.main()


class RerankerNormalizeTests(unittest.TestCase):
    def test_sigmoid_to_logit(self):
        from enterprise_rag.retrieval.reranker import normalize_scores

        out = normalize_scores([0.5, 0.9, 0.0001])
        self.assertAlmostEqual(out[0], 0.0, places=5)
        self.assertGreater(out[1], 2.0)
        self.assertLess(out[2], -9.0)
        self.assertEqual(normalize_scores([7.2, -3.1]), [7.2, -3.1])


class LocalProviderTests(unittest.TestCase):
    def test_local_provider_degrades_gracefully(self):
        from enterprise_rag.llm.providers import LLMRouter

        r = LLMRouter(make_settings(llm_provider="local"))
        # transformers/torch are absent in the minimal test env -> falls back to extractive, no crash
        if r._local.available():
            self.skipTest("transformers installed")
        self.assertIsNone(r.current())
        self.assertIn("extractive", r.describe())


class CalibrationTests(unittest.TestCase):
    def test_threshold_separates_classes(self):
        from enterprise_rag.calibration import best_threshold

        t, stats = best_threshold([2.0, 5.0, 8.0, 3.5], [-9.0, -7.5, -6.0, -10.0])
        self.assertTrue(-6.0 < t <= 2.0)
        self.assertEqual(stats["balanced_accuracy"], 1.0)
        # overlapping classes: still returns something sensible and prefers answering on ties
        t2, s2 = best_threshold([1.0, -4.0, 6.0], [-3.0, -8.0])
        self.assertGreater(s2["balanced_accuracy"], 0.7)
        with self.assertRaises(ValueError):
            best_threshold([], [1.0])
