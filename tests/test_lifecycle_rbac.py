import tempfile
import unittest
from pathlib import Path

from enterprise_rag.retrieval.access import Filters, infer_filters

from helpers import SAMPLE, ingest, make_services, wait_ready


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.svc = make_services()
        self.u = self.svc.db.create_user("owner", "x")

    def tearDown(self):
        self.svc.close()

    def test_delete_purges_every_store_and_redacts_audit(self):
        svc, u = self.svc, self.u
        doc = ingest(svc, u, SAMPLE / "policy.pdf")
        csv = ingest(svc, u, SAMPLE / "sales.csv")
        svc.db.add_audit(u, "owner", "upload", "policy.pdf (1 bytes)", doc_ids=[doc["id"]])
        r = svc.agent.chat(u, "How many days per week can employees work remotely?", "s1")
        self.assertIn("three days", r["answer"])
        audit = svc.db.list_audit(10)
        self.assertTrue(any("three days" in a["detail"] for a in audit if a["action"] == "chat"))
        self.assertGreater(svc.store.count(), 0)

        res = svc.lifecycle.delete_document(u, doc["id"])
        self.assertTrue(res.deleted, res.errors)
        scope = svc.access.scope(u)
        self.assertNotIn(doc["id"], scope.docs)
        self.assertIn(csv["id"], scope.docs)
        self.assertEqual([h for h in svc.store.query([0.1] * 384, 50, [doc["id"]])], [])
        self.assertEqual(svc.indexes.search(u, "remote work days", 5, {doc["id"]}), [])
        self.assertIsNone(svc.db.get_document(doc["id"]))
        # cached answer that cited the deleted document is gone, audit text is redacted
        again = svc.agent.chat(u, "How many days per week can employees work remotely?", "s2")
        self.assertNotIn("three days", again["answer"])
        after = svc.db.list_audit(50)
        self.assertFalse(any("three days" in a["detail"] for a in after if doc["id"] in a["doc_ids"]))
        redacted = [a for a in after if "[deleted]" in a["doc_ids"]]
        self.assertTrue(redacted and all("redacted" in a["detail"] for a in redacted))

    def test_partial_failure_hides_document_then_retry_completes(self):
        svc, u = self.svc, self.u
        doc = ingest(svc, u, SAMPLE / "policy.pdf")
        real = svc.store.delete_document
        calls = {"n": 0}

        def flaky(doc_id):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("chroma down")
            return real(doc_id)

        svc.store.delete_document = flaky
        res = svc.lifecycle.delete_document(u, doc["id"])
        self.assertFalse(res.deleted)
        self.assertIn("vectors", res.errors[0])
        self.assertEqual(svc.db.get_document(doc["id"])["status"], "deleting")
        self.assertNotIn(doc["id"], svc.access.scope(u).docs)  # already invisible to retrieval
        self.assertEqual(svc.lifecycle.retry_pending(older_than_s=0), 1)
        self.assertIsNone(svc.db.get_document(doc["id"]))

    def test_content_hash_dedupe_and_idempotent_retry(self):
        svc, u = self.svc, self.u
        a = ingest(svc, u, SAMPLE / "notes.md")
        n_chunks = a["chunks"]
        work = Path(tempfile.mkdtemp()) / "notes.md"
        work.write_bytes((SAMPLE / "notes.md").read_bytes())
        from enterprise_rag.ingestion.pipeline import sha256_of_file

        doc, is_new = svc.ingestion.submit(u, work, "notes-copy.md", sha256_of_file(work), 10)
        self.assertFalse(is_new)
        self.assertEqual(doc["id"], a["id"])
        # re-running a finished/failed job never duplicates chunks
        copy = Path(tempfile.mkdtemp()) / "notes.md"  # the pipeline deletes the upload after success
        copy.write_bytes((SAMPLE / "notes.md").read_bytes())
        svc.db.update_document(a["id"], status="queued", source_path=str(copy))
        svc.ingestion.run_job(a["id"])
        wait_ready(svc, u, a["id"])
        self.assertEqual(svc.db.get_document(a["id"])["chunks"], n_chunks)
        self.assertEqual(len(svc.store.get_by_ids([f"{a['id']}:{i}" for i in range(n_chunks + 3)])), n_chunks)

    def test_failed_job_keeps_upload_and_can_be_retried(self):
        svc, u = self.svc, self.u
        bad = Path(tempfile.mkdtemp()) / "x.pdf"
        bad.write_bytes(b"not a pdf")
        from enterprise_rag.ingestion.pipeline import sha256_of_file

        doc, _ = svc.ingestion.submit(u, bad, "x.pdf", sha256_of_file(bad), 9)
        d = wait_ready(svc, u, doc["id"])
        self.assertEqual(d["status"], "failed")
        self.assertTrue(Path(d["source_path"]).exists())  # kept for retry
        bad.write_bytes((SAMPLE / "policy.pdf").read_bytes())  # "fix" the file in place
        row = svc.ingestion.retry(u, doc["id"])
        self.assertIsNotNone(row)
        self.assertEqual(wait_ready(svc, u, doc["id"])["status"], "ready")
        self.assertIsNone(svc.ingestion.retry(u, doc["id"]))  # ready documents cannot be retried

    def test_dispatch_failure_is_a_visible_failure(self):
        svc, u = self.svc, self.u

        class Broken:
            kind = "queue"

            def dispatch(self, doc_id):
                raise ConnectionError("redis down")

            def shutdown(self):
                pass

        svc.ingestion.dispatcher = Broken()
        work = Path(tempfile.mkdtemp()) / "n.md"
        work.write_text("# T\n\nhello world this is a document with enough words in it.")
        from enterprise_rag.ingestion.pipeline import sha256_of_file

        doc, _ = svc.ingestion.submit(u, work, "n.md", sha256_of_file(work), 50)
        row = svc.db.get_document(doc["id"])
        self.assertEqual(row["status"], "failed")
        self.assertIn("queue", row["error"])


class RbacTests(unittest.TestCase):
    def setUp(self):
        self.svc = make_services()
        self.a = self.svc.db.create_user("alice", "x")
        self.b = self.svc.db.create_user("bob", "x")
        self.doc = ingest(self.svc, self.a, SAMPLE / "policy.pdf")

    def tearDown(self):
        self.svc.close()

    def test_no_access_without_share_then_access_then_revoked(self):
        svc = self.svc
        q = "How many days per week can employees work remotely?"
        self.assertNotIn("three days", svc.agent.chat(self.b, q, "b1")["answer"])
        svc.db.share_document(self.doc["id"], self.b, self.a)
        self.assertIn(self.doc["id"], svc.access.scope(self.b).docs)
        self.assertIn("three days", svc.agent.chat(self.b, q, "b2")["answer"])
        svc.db.unshare_document(self.doc["id"], self.b)
        svc.cache.invalidate_user(self.b)
        self.assertNotIn("three days", svc.agent.chat(self.b, q, "b3")["answer"])

    def test_requested_doc_ids_can_only_narrow_never_widen(self):
        svc = self.svc
        other = ingest(svc, self.b, SAMPLE / "notes.md")
        scope = svc.access.scope(self.a, [self.doc["id"], other["id"]])  # alice asks for bob's doc too
        self.assertEqual(scope.doc_ids, [self.doc["id"]])

    def test_vector_query_filters_inside_the_store(self):
        svc = self.svc
        qv = svc.embedder.embed_query("remote work")
        self.assertEqual(svc.store.query(qv, 10, []), [])
        self.assertEqual(svc.store.query(qv, 10, ["not-a-doc-id"]), [])
        hits = svc.store.query(qv, 10, [self.doc["id"]])
        self.assertTrue(hits and all(h.metadata["doc_id"] == self.doc["id"] for h in hits))

    def test_metadata_prefilters(self):
        svc, u = self.svc, self.a
        scope = svc.access.scope(u)
        r = svc.retriever.retrieve(scope, "policy", Filters(pages=(2, 2)), 10)
        self.assertTrue(r.hits and all(h.metadata["page"] <= 2 <= h.metadata["page_end"] for h in r.hits))
        r = svc.retriever.retrieve(scope, "policy", Filters(element_types=["table"]), 10)
        self.assertEqual(r.hits, [])  # a plain-text PDF has no table chunks
        r = svc.retriever.retrieve(scope, "policy", Filters(date_from=29990101), 10)
        self.assertEqual(r.hits, [])
        self.assertEqual(infer_filters("what does page 4 say").pages, (4, 4))
        self.assertEqual(infer_filters("pages 2 to 5").pages, (2, 5))
        self.assertTrue(infer_filters("revenue").is_empty())

    def test_share_requires_owner_and_deleting_owner_user_removes_shares(self):
        svc = self.svc
        svc.db.share_document(self.doc["id"], self.b, self.a)
        self.assertEqual([s["username"] for s in svc.db.list_shares(self.doc["id"])], ["bob"])
        svc.purge_user(self.a)
        self.assertEqual(svc.db.list_shares(self.doc["id"]), [])
        self.assertEqual(svc.access.scope(self.b).docs, {})


if __name__ == "__main__":
    unittest.main()
