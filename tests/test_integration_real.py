"""Tests against the REAL third-party stack. Each class skips itself when its
dependency is missing, so the suite stays green on a minimal install, but CI
installs everything and therefore runs all of them."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.ingestion.pipeline import sha256_of_file

from helpers import make_services, make_settings, wait_ready, write_sample_files


def have(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


@unittest.skipUnless(have("chromadb"), "chromadb not installed")
class ChromaStoreTests(unittest.TestCase):
    def test_roundtrip_filters_and_delete(self):
        from enterprise_rag.retrieval.vector_store import ChromaStore

        store = ChromaStore(Path(tempfile.mkdtemp()), "test_collection")
        e = lambda *v: list(v) + [0.0] * (4 - len(v))  # noqa: E731
        store.upsert(
            ["a:0", "a:1", "b:0"],
            [e(1, 0), e(0, 1), e(1, 0.1)],
            ["alpha", "beta", "gamma"],
            [{"owner_id": 1, "doc_id": "a", "page": 1, "page_end": 1, "element_type": "prose", "doc_day": 20260101},
             {"owner_id": 1, "doc_id": "a", "page": 2, "page_end": 2, "element_type": "prose", "doc_day": 20260101},
             {"owner_id": 2, "doc_id": "b", "page": -1, "page_end": -1, "element_type": "prose", "doc_day": 20260101}],
        )
        hits = store.query(e(1, 0), 10, ["a"])
        self.assertEqual([h.id for h in hits][0], "a:0")
        self.assertEqual({h.id for h in hits}, {"a:0", "a:1"})  # doc b is not in the allow-list -> never returned
        self.assertEqual({h.id for h in store.query(e(1, 0), 10, ["a", "b"])}, {"a:0", "a:1", "b:0"})
        self.assertEqual(store.query(e(1, 0), 5, ["zzz"]), [])
        self.assertEqual(store.query(e(1, 0), 5, []), [])
        from enterprise_rag.retrieval.access import Filters

        self.assertEqual([h.id for h in store.query(e(1, 0), 10, ["a"], Filters(pages=(2, 2)))], ["a:1"])
        self.assertEqual(store.query(e(1, 0), 10, ["a"], Filters(element_types=["table"])), [])
        self.assertEqual({h.id for h in store.get_by_ids(["a:1", "nope"])}, {"a:1"})
        # per-collection calibration lives in the collection metadata
        self.assertTrue(store.set_calibration({"rerank_min_score": -3.5}))
        self.assertEqual(store.get_calibration()["rerank_min_score"], -3.5)
        self.assertEqual(sum(len(b) for b in store.iter_owner(1)), 2)
        store.delete_document("a")
        self.assertEqual(store.query(e(1, 0), 5, ["a"]), [])
        self.assertEqual(store.count(), 1)


@unittest.skipUnless(have("chromadb", "langgraph"), "chromadb/langgraph not installed")
class RealStackPipelineTests(unittest.TestCase):
    def test_chroma_plus_langgraph_end_to_end(self):
        svc = make_services(vector_backend="chroma")
        try:
            self.assertEqual(svc.agent.engine, "langgraph")  # real LangGraph compiled our topology
            u = svc.db.create_user("real", "x")
            files = write_sample_files(Path(tempfile.mkdtemp()))
            for key in ("pdf", "csv"):
                p = files[key]
                doc, _ = svc.ingestion.submit(u, p, p.name, sha256_of_file(p), p.stat().st_size)
                self.assertEqual(wait_ready(svc, u, doc["id"])["status"], "ready")
            r = svc.agent.chat(u, "How many days per week can employees work remotely?", "s1")
            self.assertIn("three days", r["answer"])
            r2 = svc.agent.chat(u, "and when are receipts required?", "s1")
            self.assertIn("25 dollars", r2["answer"])
            r3 = svc.agent.chat(u, "What is the total revenue by region?", "s2")
            self.assertIn("Computed exactly", r3["answer"])
            events = list(svc.agent.chat_stream(u, "meal reimbursement", "s3"))
            self.assertEqual(events[-1]["event"], "done")
        finally:
            svc.close()


@unittest.skipUnless(have("mlflow"), "mlflow not installed")
class MlflowTests(unittest.TestCase):
    def test_tracker_writes_metrics(self):
        import time

        from enterprise_rag.tracking.mlflow_tracker import Tracker

        d = tempfile.mkdtemp()
        t = Tracker(make_settings(d, mlflow_enabled=True))
        t.log_query({"latency_total_ms": 12.0, "top_score": 3.2})
        t.log_ingestion({"chunks": 10.0})
        deadline = time.time() + 30
        while time.time() < deadline and t._client is None and t.enabled:
            time.sleep(0.1)
        t.close()
        self.assertTrue(t.enabled, "MLflow tracker disabled itself after an error")
        runs = t._client.search_runs([t._client.get_experiment_by_name("enterprise-rag").experiment_id])
        self.assertTrue(any("query.latency_total_ms" in r.data.metrics for r in runs))


@unittest.skipUnless(have("langchain_core"), "langchain-core not installed")
class LangChainAdapterTests(unittest.TestCase):
    def test_retriever_returns_documents(self):
        from enterprise_rag.retrieval.langchain_adapter import HybridLangChainRetriever

        svc = make_services()
        try:
            u = svc.db.create_user("lc", "x")
            p = write_sample_files(Path(tempfile.mkdtemp()))["pdf"]
            doc, _ = svc.ingestion.submit(u, p, p.name, sha256_of_file(p), 1)
            wait_ready(svc, u, doc["id"])
            r = HybridLangChainRetriever(retriever=svc.retriever, scope=svc.access.scope(u), k=3)
            docs = r.invoke("remote work days")
            self.assertTrue(docs and "page" in docs[0].metadata)
        finally:
            svc.close()


@unittest.skipUnless(
    os.getenv("RUN_MODEL_TESTS") == "1" and have("sentence_transformers"),
    "set RUN_MODEL_TESTS=1 (downloads ~170 MB of free models)",
)
class RealModelTests(unittest.TestCase):
    def test_minilm_embeddings_are_semantic(self):
        import numpy as np

        from enterprise_rag.retrieval.embeddings import MiniLMEmbedder

        emb = MiniLMEmbedder("sentence-transformers/all-MiniLM-L6-v2")
        a, b, c = emb.embed_documents(
            ["Employees may work from home three days a week.",
             "Remote work is allowed up to 3 days weekly.",
             "The cafeteria serves pasta on Fridays."]
        )
        self.assertEqual(len(a), 384)
        self.assertGreater(np.dot(a, b), np.dot(a, c) + 0.2)

    def test_cross_encoder_orders_and_scale(self):
        from enterprise_rag.retrieval.reranker import CrossEncoderReranker

        rr = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
        q = "How many days can employees work remotely?"
        scores = rr.score(q, ["Employees may work remotely up to three days per week.",
                              "The office cafeteria serves pasta on Fridays."])
        print("cross-encoder logits (relevant, irrelevant):", scores)
        self.assertIsNotNone(scores)
        self.assertGreater(scores[0], scores[1] + 3)
        self.assertGreater(scores[0], make_settings().rerank_min_score)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(have("redis"), "redis client not installed")
class RedisOptionalTests(unittest.TestCase):
    """Runs only when a Redis server is reachable (CI service container / local docker)."""

    def test_kv_contract_against_real_redis(self):
        import os

        url = os.getenv("TEST_REDIS_URL")
        if not url:
            self.skipTest("set TEST_REDIS_URL=redis://localhost:6379/15 to run against a real Redis")
        from enterprise_rag.infra.kv import AnswerCache, QuotaManager, RateLimiter, make_kv

        kv = make_kv(url)
        self.assertTrue(kv.ping())
        rl = RateLimiter(kv, 2, 60)
        key = f"it-{os.getpid()}"
        self.assertEqual([rl.allow(key) for _ in range(3)], [True, True, False])
        cache = AnswerCache(kv, 60)
        cache.put("k", {"answer": "a"}, 99, ["docX"])
        self.assertEqual(cache.invalidate_doc("docX"), 1)
        q = QuotaManager(kv, 10, 0)
        q.record(98765, 11)
        with self.assertRaises(Exception):
            q.check(98765)
