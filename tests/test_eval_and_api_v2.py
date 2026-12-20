import io
import unittest
from pathlib import Path
from types import SimpleNamespace

from enterprise_rag.api import main as api
from enterprise_rag.calibration import ThresholdProvider, best_threshold
from enterprise_rag.evaluation import (
    chunk_matches, evidence_items, gate, is_refusal, load_golden, parse_thresholds, refusal_accuracy,
    retrieval_metrics, validate_case,
)
from enterprise_rag.retrieval.reranker import CrossEncoderReranker, score_stats
from enterprise_rag.retrieval.vector_store import InMemoryStore

from helpers import SAMPLE, make_services, wait_ready

ROOT = Path(__file__).resolve().parents[1]
REQ = SimpleNamespace(client=SimpleNamespace(host="7.7.7.7"))


class GoldenSetTests(unittest.TestCase):
    def test_shipped_golden_set_is_valid_and_covers_all_types(self):
        cases = load_golden(ROOT / "eval" / "golden_set.jsonl")
        self.assertEqual({c["type"] for c in cases}, {"exact_lookup", "table_math", "multi_hop", "unanswerable"})
        self.assertTrue(all(c["must_refuse"] for c in cases if c["type"] == "unanswerable"))
        load_golden(ROOT / "eval" / "golden_set.template.jsonl")  # template stays valid too

    def test_schema_errors_are_reported(self):
        self.assertTrue(validate_case({"id": "x", "type": "nope", "question": "q"}))
        self.assertIn("unanswerable cases need must_refuse=true",
                      validate_case({"id": "x", "type": "unanswerable", "question": "q", "must_refuse": False}))
        self.assertTrue(validate_case({"id": "x", "type": "multi_hop", "question": "q", "expected_docs": ["a.pdf"],
                                       "expected_terms": ["t"]}))  # needs two evidence places
        ok = {"id": "x", "type": "exact_lookup", "question": "q", "expected_docs": ["a.pdf"], "expected_terms": ["t"],
              "expected_pages": [{"doc": "a.pdf", "pages": [2]}]}
        self.assertEqual(validate_case(ok), [])


class MetricTests(unittest.TestCase):
    def test_recall_and_mrr_against_expected_pages(self):
        cases = [
            {"id": "a", "type": "exact_lookup", "question": "qa", "expected_docs": ["d.pdf"],
             "expected_pages": [{"doc": "d.pdf", "pages": [3]}]},
            {"id": "b", "type": "multi_hop", "question": "qb", "expected_docs": ["d.pdf"],
             "expected_pages": [{"doc": "d.pdf", "pages": [1]}, {"doc": "d.pdf", "pages": [9]}]},
            {"id": "c", "type": "unanswerable", "question": "qc", "must_refuse": True},
        ]
        runs = {
            "qa": [{"filename": "d.pdf", "page": 5}, {"filename": "x.pdf", "page": 3}, {"filename": "d.pdf", "page": 2, "page_end": 3}],
            "qb": [{"filename": "d.pdf", "page": 1}, {"filename": "d.pdf", "page": 4}, {"filename": "d.pdf", "page": 9}],
        }
        m = retrieval_metrics(cases, lambda q: runs[q], ks=(1, 3))
        self.assertEqual(m["n_cases"], 2)  # unanswerable excluded from retrieval metrics
        self.assertAlmostEqual(m["recall@1"], (0 + 0.5) / 2)  # b: only page 1 found in top-1
        self.assertAlmostEqual(m["recall@3"], (1 + 1) / 2)  # page_end range [2,3] covers page 3
        self.assertAlmostEqual(m["mrr"], (1 / 3 + 1) / 2)
        self.assertTrue(chunk_matches({"filename": "d.pdf", "page": 2, "page_end": 4}, evidence_items(cases[0])[0]))

    def test_refusal_accuracy_counts_both_directions(self):
        cases = [{"id": "1", "must_refuse": True}, {"id": "2", "must_refuse": False}, {"id": "3", "must_refuse": True}]
        r = refusal_accuracy(cases, {"1": "I could not find this in the uploaded documents.",
                                     "2": "I could not find anything about 2022 in your documents.",  # wrongly refused
                                     "3": "Revenue was 5 [1]."})  # wrongly answered
        self.assertAlmostEqual(r["refusal_accuracy"], 1 / 3)
        self.assertEqual(sorted(r["refusal_errors"]), ["2", "3"])
        self.assertTrue(is_refusal("You have no processed documents yet."))
        self.assertFalse(is_refusal("Based on your documents: ..."))

    def test_gates_and_threshold_parsing(self):
        th = parse_thresholds("faithfulness=0.95,refusal_accuracy=1")
        self.assertEqual((th["faithfulness"], th["answer_relevancy"]), (0.95, 0.80))
        ok, fails = gate({"faithfulness": 0.9, "context_precision": 0.9, "answer_relevancy": 0.9, "refusal_accuracy": 1.0}, th)
        self.assertFalse(ok)
        self.assertIn("faithfulness", fails[0])
        self.assertTrue(gate({"faithfulness": 0.96, "context_precision": 0.71, "answer_relevancy": 0.8, "refusal_accuracy": 1.0}, th)[0])


class CalibrationAndRerankTests(unittest.TestCase):
    def test_threshold_is_stored_per_collection_and_falls_back_to_default(self):
        a, b = InMemoryStore(), InMemoryStore()
        pa, pb = ThresholdProvider(a, -5.0, ttl=0), ThresholdProvider(b, -5.0, ttl=0)
        self.assertEqual(pa.get(), -5.0)
        t, stats = best_threshold([3.0, 5.0, 8.0], [-9.0, -7.0, -2.0])
        self.assertTrue(pa.set(t, stats))
        self.assertEqual(pa.get(), t)
        self.assertEqual(pb.get(), -5.0)  # another collection keeps its own value
        self.assertEqual(pa.describe()["balanced_accuracy"], 1.0)

    def test_agent_uses_the_collection_threshold_in_the_cache_key(self):
        svc = make_services()
        try:
            u = svc.db.create_user("c", "x")
            from helpers import ingest

            ingest(svc, u, SAMPLE / "policy.pdf")
            q = "How many days per week can employees work remotely?"
            svc.agent.chat(u, q, "c1")
            self.assertEqual(svc.agent.chat(u, q, "c2")["metrics"]["cache_hit"], 1.0)
            svc.thresholds.set(-2.0, {})  # recalibration invalidates cached answers
            svc.thresholds._cached = None
            self.assertEqual(svc.agent.chat(u, q, "c3")["metrics"]["cache_hit"], 0.0)
        finally:
            svc.close()

    def test_score_distribution_stats(self):
        st = score_stats([9.0, 2.0, -1.0, 4.0], [2, 0, 1, 3])  # re-ranker promoted original #2 to the top
        self.assertEqual((st["rerank_max"], st["rerank_min"]), (9.0, -1.0))
        self.assertEqual(st["top1_changed"], 1.0)
        self.assertGreater(st["rank_shift_mean"], 0)
        self.assertEqual(score_stats([], []), {})

    def test_onnx_request_degrades_without_crashing(self):
        rr = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2", True, backend="onnx")
        loaded = rr.load()  # sentence-transformers absent here -> disabled, never raises
        self.assertEqual(rr.active, loaded)


class JobShareAdminApiTests(unittest.TestCase):
    def setUp(self):
        self.svc = make_services()
        api.register(REQ, SimpleNamespace(username="boss", password="password123"), self.svc)
        api.register(REQ, SimpleNamespace(username="emp", password="password123"), self.svc)
        self.admin = api.CurrentUser(1, "boss", "admin")
        self.emp = api.CurrentUser(2, "emp", "user")

    def tearDown(self):
        self.svc.close()

    def upload(self, user, name="notes.md"):
        res = api.upload_documents(REQ, [SimpleNamespace(filename=name, file=io.BytesIO((SAMPLE / name).read_bytes()))],
                                   user, self.svc).results[0]
        wait_ready(self.svc, user.id, res.document.id)
        return res.document.id

    def test_job_status_retry_and_conflict(self):
        doc = self.upload(self.emp)
        job = api.document_job(doc, self.emp, self.svc)
        self.assertEqual((job["status"], job["can_retry"]), ("ready", False))
        with self.assertRaises(api.HTTPException) as e:
            api.retry_document(REQ, doc, self.emp, self.svc)
        self.assertEqual(e.exception.status_code, 409)
        with self.assertRaises(api.HTTPException):
            api.document_job(doc, self.admin, self.svc)  # not the owner

    def test_share_unshare_and_shared_with_me(self):
        doc = self.upload(self.admin)
        api.share_document(REQ, doc, SimpleNamespace(username="emp"), self.admin, self.svc)
        self.assertEqual([d["id"] for d in api.shared_with_me(self.emp, self.svc)], [doc])
        self.assertEqual(api._validated_doc_ids(self.svc, self.emp, [doc]), [doc])
        api.unshare_document(REQ, doc, 2, self.admin, self.svc)
        self.assertEqual(api.shared_with_me(self.emp, self.svc), [])
        with self.assertRaises(api.HTTPException):
            api.share_document(REQ, doc, SimpleNamespace(username="emp"), self.emp, self.svc)  # emp does not own it

    def test_delete_returns_204_or_202_with_pending_steps(self):
        doc = self.upload(self.emp)
        real = self.svc.store.delete_document
        self.svc.store.delete_document = lambda d: (_ for _ in ()).throw(ConnectionError("down"))
        r = api.delete_document(REQ, doc, self.emp, self.svc)
        self.assertEqual(r.status_code, 202)
        self.svc.store.delete_document = real
        self.assertEqual(self.svc.lifecycle.retry_pending(0), 1)
        doc2 = self.upload(self.emp, "notes.md")
        self.assertEqual(api.delete_document(REQ, doc2, self.emp, self.svc).status_code, 204)

    def test_llm_errors_hidden_from_non_admins_and_admin_tools(self):
        r = api._public({"answer": "x", "llm_error": "HTTP 401 key=abc"}, self.emp)
        self.assertEqual(r["llm_error"], "AI model unavailable")
        self.assertIn("401", api._public({"answer": "x", "llm_error": "HTTP 401"}, self.admin)["llm_error"])
        t = api.admin_llm_test(self.admin, self.svc)
        self.assertFalse(t["ok"])
        self.assertIn("extractive", t["error"])
        api.admin_set_role(REQ, 2, SimpleNamespace(role="admin"), self.admin, self.svc)
        self.assertEqual(self.svc.db.get_user(2)["role"], "admin")
        with self.assertRaises(api.HTTPException):
            api.admin_set_role(REQ, 1, SimpleNamespace(role="user"), self.admin, self.svc)  # own role is protected
        self.assertEqual(api.admin_usage(30, self.admin, self.svc), [])
        self.assertEqual(api.my_usage(self.emp, self.svc)["tokens_today"], 0)


if __name__ == "__main__":
    unittest.main()
