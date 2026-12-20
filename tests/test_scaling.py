"""Multi-worker safety: shared keyword index, cache versions, job recovery."""
import multiprocessing as mp
import tempfile
import time
import unittest
from pathlib import Path

from enterprise_rag.db import Database
from enterprise_rag.retrieval.keyword import FTSKeywordIndex, fts5_available
from enterprise_rag.security import DBLoginThrottle

from helpers import make_services, make_settings


def _writer(path, owner, prefix, n):
    idx = FTSKeywordIndex(Path(path))
    for start in range(0, n, 20):
        idx.add_chunks(owner, [(f"{prefix}:{i}", prefix, f"quarterly report number {prefix} item {i}")
                               for i in range(start, start + 20)])


@unittest.skipUnless(fts5_available(), "SQLite FTS5 not available")
class KeywordIndexTests(unittest.TestCase):
    def test_persistence_search_filter_remove(self):
        path = Path(tempfile.mkdtemp()) / "k.db"
        a = FTSKeywordIndex(path)
        a.add_chunks(1, [("d1:0", "d1", "remote work policy three days"),
                         ("d2:0", "d2", "expense reimbursement meals travel")])
        b = FTSKeywordIndex(path)  # a second "worker" / a restart sees the same data
        self.assertEqual(b.search(1, "remote work", 5)[0][0], "d1:0")
        self.assertEqual(b.search(1, "meals", 5, {"d2"})[0][0], "d2:0")
        self.assertEqual(b.search(1, "meals", 5, {"d1"}), [])
        self.assertEqual(b.search(2, "remote", 5), [])  # other tenant sees nothing
        a.remove_document(1, "d1")
        self.assertEqual(b.search(1, "remote work", 5), [])

    def test_stemming_and_odd_queries(self):
        idx = FTSKeywordIndex(Path(tempfile.mkdtemp()) / "k.db")
        idx.add_chunks(1, [("d:0", "d", "company policies about expenses")])
        self.assertTrue(idx.search(1, "policy expense", 5))
        for q in ['"', "AND OR NOT", "a*b ( ) -", "' ; DROP TABLE x; --", ""]:
            idx.search(1, q, 5)  # must never raise

    def test_rebuild_from_loader_when_missing(self):
        path = Path(tempfile.mkdtemp()) / "k.db"
        rows = [("c1", "dA", "alpha beta gamma"), ("c2", "dA", "delta epsilon")]
        idx = FTSKeywordIndex(path, loader=lambda owner: rows)
        self.assertEqual(idx.search(7, "epsilon", 3)[0][0], "c2")

    def test_two_processes_write_concurrently(self):
        path = str(Path(tempfile.mkdtemp()) / "k.db")
        ctx = mp.get_context("fork")
        procs = [ctx.Process(target=_writer, args=(path, 1, f"p{i}", 200)) for i in range(3)]
        [p.start() for p in procs]
        [p.join(60) for p in procs]
        self.assertTrue(all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs])
        idx = FTSKeywordIndex(Path(path))
        total = 0
        for prefix in ("p0", "p1", "p2"):
            total += len(idx.search(1, f"report number {prefix}", 1000, {prefix}))
        self.assertEqual(total, 600)


class SharedStateTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "a.db"

    def test_versions_shared_between_connections(self):
        a, b = Database(self.path), Database(self.path)
        self.assertEqual(b.get_version(1), 0)
        a.bump_version(1); a.bump_version(1)
        self.assertEqual(b.get_version(1), 2)

    def test_login_throttle_shared(self):
        a, b = Database(self.path), Database(self.path)
        ta, tb = DBLoginThrottle(a, 3, 60), DBLoginThrottle(b, 3, 60)
        for _ in range(3):
            ta.record_failure("u|ip")
        self.assertTrue(tb.blocked("u|ip"))
        tb.reset("u|ip")
        self.assertFalse(ta.blocked("u|ip"))

    def test_stale_jobs_only(self):
        db = Database(self.path)
        u = db.create_user("x", "h")
        live = db.create_document(u, "live.pdf", "pdf", "1", 1)
        dead = db.create_document(u, "dead.pdf", "pdf", "2", 1)
        db.update_document(live, status="processing")
        db.update_document(dead, status="processing")
        time.sleep(2.5)
        db.touch_document(live)  # heartbeat from a healthy worker
        n = db.fail_stale_jobs(processing_after=1, queued_after=3600)
        self.assertEqual(n, 1)
        self.assertEqual(db.get_document(live)["status"], "processing")
        self.assertEqual(db.get_document(dead)["status"], "failed")

    def test_multiple_workers_require_shared_vector_db(self):
        with self.assertRaises(RuntimeError) as e:
            make_services(vector_backend="chroma", api_workers=2)
        self.assertIn("chroma_http", str(e.exception))

    def test_cache_invalidated_across_workers(self):
        # two Services objects on one data dir ~ two workers: a bump in one invalidates the other's cache key
        s = make_settings()
        w1 = make_services(data_dir=s.data_dir)
        w2 = make_services(data_dir=s.data_dir)
        try:
            uid = w1.db.create_user("c", "x")
            v0 = w2.db.get_version(uid)
            w1.db.bump_version(uid)
            self.assertEqual(w2.db.get_version(uid), v0 + 1)
        finally:
            w1.close(); w2.close()


if __name__ == "__main__":
    unittest.main()
