import tempfile
import unittest
from pathlib import Path

from enterprise_rag.agent.prompts import NO_ANSWER_TEXT
from enterprise_rag.ingestion.pipeline import sha256_of_file
from enterprise_rag.llm.providers import LLMError
from enterprise_rag.retrieval.bm25 import tokenize

from helpers import make_services, wait_ready, write_sample_files


class FakeReranker:
    """Scores by token overlap: relevant ~ +5, unrelated ~ -10 (like a cross-encoder)."""
    active = True

    def load(self):
        return True

    def score(self, query, passages):
        q = set(tokenize(query))
        return [5.0 * len(q & set(tokenize(p))) / max(len(q), 1) * 2 - 10 + 5 for p in passages]


class FakeLLM:
    name = "fake-llm"

    def __init__(self, fail=False, text="Remote work is allowed three days a week [1]."):
        self.fail, self.text, self.calls = fail, text, []

    def available(self):
        return True

    def generate(self, messages, max_tokens=None):
        self.calls.append(messages)
        if self.fail:
            raise LLMError("boom")
        return self.text

    def stream(self, messages, max_tokens=None):
        self.calls.append(messages)
        if self.fail:
            raise LLMError("boom")
        for w in self.text.split(" "):
            yield w + " "


class AgentPathTests(unittest.TestCase):
    def setUp(self):
        self.svc = make_services(rerank_min_score=-3.0)
        self.svc.reranker = FakeReranker()
        self.svc.retriever.reranker = self.svc.reranker
        self.tmp = Path(tempfile.mkdtemp())
        files = write_sample_files(self.tmp)
        self.u = self.svc.db.create_user("u", "x")
        p = files["pdf"]
        doc, _ = self.svc.ingestion.submit(self.u, p, p.name, sha256_of_file(p), 1)
        wait_ready(self.svc, self.u, doc["id"])

    def tearDown(self):
        self.svc.close()

    def test_weak_evidence_refuses(self):
        r = self.svc.agent.chat(self.u, "What is the airspeed velocity of an unladen swallow?", "a")
        self.assertEqual(r["answer"], NO_ANSWER_TEXT)
        self.assertEqual(r["sources"], [])
        self.assertTrue(any("Evidence check" in t for t in r["trace"]))

    def test_strong_evidence_answers(self):
        r = self.svc.agent.chat(self.u, "remote work days per week", "b")
        self.assertNotEqual(r["answer"], NO_ANSWER_TEXT)
        self.assertEqual(r["metrics"]["reranked"], 1.0)

    def test_retry_on_weak_then_recover(self):
        # first-pass query is full of noise words; the keyword reformulation matches
        r = self.svc.agent.chat(self.u, "tell me please about remote work days thanks regards", "c")
        self.assertTrue(r["answer"])

    def test_llm_path_and_prompt(self):
        llm = FakeLLM()
        self.svc.llm.current = lambda: llm
        r = self.svc.agent.chat(self.u, "remote work days per week", "d")
        self.assertEqual(r["answer"], "Remote work is allowed three days a week [1].")
        self.assertEqual(r["model"], "fake-llm")
        self.assertEqual(r["sources"][0]["n"], 1)
        system = llm.calls[-1][0]["content"]
        self.assertIn("ONLY", system)
        self.assertIn("Context passages", llm.calls[-1][-1]["content"])

    def test_llm_failure_falls_back_to_extractive(self):
        self.svc.llm.current = lambda: FakeLLM(fail=True)
        r = self.svc.agent.chat(self.u, "remote work days per week", "e")
        self.assertIn("three days", r["answer"])
        self.assertIn("fallback", r["model"])

    def test_stream_llm_and_failure(self):
        self.svc.llm.current = lambda: FakeLLM()
        ev = list(self.svc.agent.chat_stream(self.u, "remote work days per week", "f"))
        self.assertGreater(sum(e["event"] == "token" for e in ev), 3)
        self.assertEqual(ev[-1]["answer"].strip(), "Remote work is allowed three days a week [1].")
        self.svc.llm.current = lambda: FakeLLM(fail=True)
        ev = list(self.svc.agent.chat_stream(self.u, "meal reimbursement per day", "g"))
        self.assertIn("60 dollars", ev[-1]["answer"])

    def test_followup_uses_llm_condense(self):
        llm = FakeLLM(text="meal reimbursement limit travel")
        self.svc.llm.current = lambda: llm
        self.svc.agent.chat(self.u, "What is the expense policy for meals?", "h")
        llm.text = "Up to 60 dollars per day [1]."
        r = self.svc.agent.chat(self.u, "how much is it?", "h")
        self.assertTrue(any("standalone" in t.lower() for t in r["trace"]))

    def test_summary_mode_includes_leading_chunks(self):
        r = self.svc.agent.chat(self.u, "Please summarize the document", "i")
        self.assertNotEqual(r["answer"], NO_ANSWER_TEXT)


if __name__ == "__main__":
    unittest.main()
