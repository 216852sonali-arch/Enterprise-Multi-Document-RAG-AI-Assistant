import tempfile
import unittest
from pathlib import Path

from enterprise_rag.ingestion.pipeline import sha256_of_file

from helpers import make_services, wait_ready, write_sample_files


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = make_services()
        cls.tmp = Path(tempfile.mkdtemp())
        cls.files = write_sample_files(cls.tmp)
        cls.alice = cls.svc.db.create_user("alice", "x")
        cls.bob = cls.svc.db.create_user("bob", "x")
        cls.docs = {}
        for key, p in cls.files.items():
            work = cls.tmp / f"up_{p.name}"
            work.write_bytes(p.read_bytes())
            doc, new = cls.svc.ingestion.submit(cls.alice, work, p.name, sha256_of_file(p), p.stat().st_size)
            assert new
            cls.docs[key] = wait_ready(cls.svc, cls.alice, doc["id"])

    @classmethod
    def tearDownClass(cls):
        cls.svc.close()

    def test_all_ready(self):
        for key, d in self.docs.items():
            self.assertEqual(d["status"], "ready", (key, d))
            self.assertGreater(d["chunks"], 0)
        self.assertEqual(self.docs["pdf"]["pages"], 3)

    def test_duplicate_detected(self):
        p = self.files["md"]
        work = self.tmp / "dup.md"
        work.write_bytes(p.read_bytes())
        doc, new = self.svc.ingestion.submit(self.alice, work, "notes.md", sha256_of_file(p), 10)
        self.assertFalse(new)
        self.assertEqual(doc["id"], self.docs["md"]["id"])

    def test_bad_file_fails_cleanly(self):
        bad = self.tmp / "broken.pdf"
        bad.write_bytes(b"garbage")
        doc, _ = self.svc.ingestion.submit(self.alice, bad, "broken.pdf", "deadbeef", 7)
        d = wait_ready(self.svc, self.alice, doc["id"])
        self.assertEqual(d["status"], "failed")
        self.assertTrue(d["error"])

    def test_answer_with_citation(self):
        r = self.svc.agent.chat(self.alice, "How many days per week can employees work remotely?", "s1")
        self.assertIn("three days", r["answer"])
        self.assertTrue(r["sources"])
        self.assertEqual(r["sources"][0]["filename"], "policy.pdf")
        self.assertEqual(r["sources"][0]["page"], 1)
        self.assertIn("latency_total_ms", r["metrics"])

    def test_csv_summary_question(self):
        r = self.svc.agent.chat(self.alice, "Give the dataset summary for sales.csv", "s2")
        self.assertIn("300 rows", r["answer"])

    def test_followup_memory(self):
        sid = "mem"
        self.svc.agent.chat(self.alice, "What is the meal reimbursement limit for business travel?", sid)
        r = self.svc.agent.chat(self.alice, "and when are receipts required?", sid)
        self.assertIn("25 dollars", r["answer"])
        self.assertTrue(any("standalone" in t.lower() for t in r["trace"]))
        msgs = self.svc.db.get_messages(self.alice, sid)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"] * 2)

    def test_multi_part_question(self):
        r = self.svc.agent.chat(self.alice, "Compare the remote work policy and the security policy", "cmp")
        files = {s["filename"] for s in r["sources"]}
        self.assertIn("policy.pdf", files)
        self.assertTrue(any("sub-queries" in t for t in r["trace"]))

    def test_doc_filter(self):
        r = self.svc.agent.chat(self.alice, "What is the launch plan?", "f", [self.docs["md"]["id"]])
        self.assertTrue(all(s["filename"] == "notes.md" for s in r["sources"]))

    def test_user_isolation(self):
        r = self.svc.agent.chat(self.bob, "How many days per week can employees work remotely?", "b1")
        self.assertIn("no processed documents", r["answer"])
        self.assertEqual(r["sources"], [])

    def test_cache(self):
        q = "What does the security policy require for laptops?"
        self.svc.agent.chat(self.alice, q, "c1")
        r2 = self.svc.agent.chat(self.alice, q, "c2")
        self.assertEqual(r2["metrics"]["cache_hit"], 1.0)
        self.assertIn("cached", r2["model"])

    def test_stream_events(self):
        events = list(self.svc.agent.chat_stream(self.alice, "What is the buddy program?", "st1"))
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds[0], "meta")
        self.assertEqual(kinds[-1], "done")
        self.assertIn("token", kinds)
        self.assertIn("mentor", events[-1]["answer"])
        saved = self.svc.db.get_messages(self.alice, "st1")
        self.assertEqual(len(saved), 2)

    def test_unrelated_stream_and_graph_engine(self):
        self.assertIn(self.svc.agent.engine, {"langgraph", "builtin-runner"})
        events = list(self.svc.agent.chat_stream(self.alice, "zzzqqq xylophone", "st2"))
        self.assertEqual(events[-1]["event"], "done")

    def test_delete_document_removes_chunks(self):
        extra = self.tmp / "temp.md"
        extra.write_text("# Temp\n\nThe zebra protocol requires flamingo approval from the director.\n" * 3)
        work = self.tmp / "temp_up.md"
        work.write_bytes(extra.read_bytes())
        doc, _ = self.svc.ingestion.submit(self.alice, work, "temp.md", sha256_of_file(extra), 100)
        wait_ready(self.svc, self.alice, doc["id"])
        r = self.svc.agent.chat(self.alice, "What does the zebra protocol require?", "d1")
        self.assertIn("flamingo", r["answer"])
        self.assertTrue(self.svc.ingestion.delete_document(self.alice, doc["id"]))
        r = self.svc.agent.chat(self.alice, "What does the zebra protocol require?", "d2")
        self.assertNotIn("flamingo", r["answer"])
        self.assertFalse(self.svc.ingestion.delete_document(self.bob, doc["id"]))


if __name__ == "__main__":
    unittest.main()
