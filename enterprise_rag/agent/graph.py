"""LangGraph RAG agent.

    load_memory -> understand_query -+-> retrieve -> grade -+-> generate -> verify -> save_memory -> END
                      |              |      ^              |      (groundedness: regenerate / trim / refuse)
                      |              |      +- expand_query +(weak evidence: retry once)
                      |              |                     +-> no_answer ----------> save_memory -> END
                      +--------------+ (answer-cache hit) -----------------------------^

* ``understand_query``: pronoun resolution, acronym expansion, page-filter inference,
  multi-part / multi-hop decomposition, cache lookup.
* ``retrieve``: RBAC-scoped hybrid search (Chroma pre-filter + FTS5 BM25 -> RRF -> cross-encoder).
* ``grade``: calibrated relevance threshold **and** year/period coverage (asked-for FY2022 must appear).
* ``generate`` / ``verify``: delimiter-fenced context, quota-aware generation, then claim-level
  groundedness verification that forces regeneration, trimming or refusal.

Every stage emits one structured JSON log line (``rid=``), token usage is metered per user and
every upstream failure degrades to quoted passages with an explicit warning instead of an error.
If ``langgraph`` is not importable the identical topology is run by a tiny built-in runner.
"""

import json
import logging
import re
import time
from collections.abc import Callable, Iterator
from typing import Any, TypedDict

from ..analytics import answer_from_tables, answer_with_generated_sql
from ..config import Settings
from ..db import Database
from ..infra.kv import AnswerCache, QuotaExceeded, QuotaManager, cache_key
from ..ingestion.tables import TableStore
from ..llm.extractive import compose_extractive_answer
from ..llm.providers import LLMError, LLMRouter
from ..obs import est_tokens, log_event, rid_var
from ..retrieval.access import AccessControl, AccessScope, Filters, infer_filters
from ..retrieval.bm25 import tokenize
from ..retrieval.hybrid import Hit, HybridRetriever
from ..tracking.mlflow_tracker import Tracker
from .prompts import (
    DECOMPOSE_SYSTEM,
    DEFAULT_GLOSSARY,
    INJECTION_PATTERNS,
    NO_ANSWER_TEXT,
    build_condense_messages,
    build_messages,
    decompose,
    expand_acronyms,
    heuristic_condense,
    is_summary_request,
    looks_dependent,
    looks_multihop,
    new_nonce,
    parse_subqueries,
    verify_claims,
    year_coverage_gap,
)

log = logging.getLogger(__name__)
END = "__end__"


class RAGState(TypedDict, total=False):
    question: str
    owner_id: int
    session_id: str
    scope: AccessScope
    filters: Filters
    defer_generation: bool
    history: list[dict[str, str]]
    standalone_question: str
    sub_queries: list[str]
    summary_mode: bool
    hits: list[Hit]
    attempts: int
    sufficient: bool
    reranked: bool
    candidates: int
    rerank_stats: dict[str, float]
    no_docs_reason: str
    retrieval_error: str
    coverage_gap: list[int]
    available_years: list[int]
    threshold: float
    cache_key: str
    cache_hit: bool
    raw_answer: str
    answer: str
    sources: list[dict[str, Any]]
    context_sources: list[dict[str, Any]]
    pending_messages: list[dict[str, str]]
    pending_passages: list[str]
    pending_calc: str
    nonce: str
    used_model: str
    llm_error: str
    degraded: bool
    warnings: list[str]
    verification: dict[str, Any]
    usage: dict[str, float]
    trace: list[str]
    timings: dict[str, float]


class Glossary:
    """Built-in acronyms + an optional user JSON file (hot-reloaded by mtime)."""

    def __init__(self, path: Any) -> None:
        self.path, self._mtime, self._data = path, -1.0, dict(DEFAULT_GLOSSARY)

    def get(self) -> dict[str, str]:
        try:
            m = self.path.stat().st_mtime
            if m != self._mtime:
                user = json.loads(self.path.read_text(encoding="utf-8"))
                self._data = {**DEFAULT_GLOSSARY, **{str(k): str(v) for k, v in user.items()}}
                self._mtime = m
        except (OSError, ValueError):
            pass
        return self._data


def _source_dict(n: int, hit: Hit) -> dict[str, Any]:
    m = hit.metadata
    text = hit.text.strip().replace("\n", " ")
    return {
        "n": n,
        "doc_id": m.get("doc_id", ""),
        "filename": m.get("filename", ""),
        "page": m.get("page", -1),
        "page_end": m.get("page_end", m.get("page", -1)),
        "section": m.get("section", ""),
        "element_type": m.get("element_type", "prose"),
        "ocr_used": bool(m.get("ocr_used", False)),
        "score": round(float(hit.score), 3),
        "snippet": text[:500] + ("…" if len(text) > 500 else ""),
    }


def _label(hit: Hit) -> str:
    m = hit.metadata
    parts = [str(m.get("filename", ""))]
    if isinstance(m.get("page"), int) and m["page"] > 0:
        parts.append(f"page {m['page']}")
    if m.get("sheet"):
        parts.append(f"sheet {m['sheet']} {m.get('cell_range', '')}".strip())
    elif m.get("section"):
        parts.append(str(m["section"]))
    return ", ".join(p for p in parts if p)


class RAGAgent:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        retriever: HybridRetriever,
        llm: LLMRouter,
        tracker: Tracker,
        tables: TableStore | None = None,
        *,
        access: AccessControl,
        cache: AnswerCache,
        quota: QuotaManager,
        thresholds: Any,
    ) -> None:
        self.s = settings
        self.db = db
        self.retriever = retriever
        self.llm = llm
        self.tracker = tracker
        self.tables = tables
        self.access = access
        self.cache = cache
        self.quota = quota
        self.thresholds = thresholds
        self.glossary = Glossary(settings.resolved_glossary_path)
        self._topology = self._build_topology()
        self._compiled = self._compile_langgraph()
        self.engine = "langgraph" if self._compiled is not None else "builtin-runner"

    # ============================================================ LLM plumbing
    def _llm_generate(
        self, state: RAGState, messages: list[dict[str, str]], stage: str = "generation", max_tokens: int | None = None
    ) -> tuple[str, str, str]:
        """Returns ``(text, model, error)``; never raises. Quota + usage accounting included."""
        provider = self.llm.current()
        if provider is None:
            return "", "", ""
        uid = state["owner_id"]
        try:
            self.quota.check(uid)
        except QuotaExceeded as exc:
            log_event(log, "quota_exceeded", logging.WARNING, user_id=uid, scope=exc.scope)
            return "", provider.name, f"quota: {exc}"
        t0 = time.perf_counter()
        try:
            text = provider.generate(messages, max_tokens)
        except LLMError as exc:
            log_event(log, "llm_error", logging.ERROR, stage=stage, model=provider.name, error=str(exc)[:300], user_id=uid)
            return "", provider.name, str(exc)
        self._meter(state, stage, provider.name, messages, text, (time.perf_counter() - t0) * 1000)
        return text, provider.name, ""

    def _meter(self, state: RAGState, stage: str, model: str, messages: list[dict[str, str]], output: str, ms: float) -> None:
        tin = sum(est_tokens(m["content"]) for m in messages)
        tout = est_tokens(output)
        cost = tin / 1000 * self.s.cost_per_1k_input + tout / 1000 * self.s.cost_per_1k_output
        usage = state["usage"]  # one shared dict per request, returned by the nodes that call the LLM
        usage["input_tokens"] += tin
        usage["output_tokens"] += tout
        usage["cost"] += cost
        uid = state["owner_id"]
        try:
            self.quota.record(uid, tin + tout)
            self.db.add_usage(uid, rid_var.get(), stage, model, tin, tout, cost)
        except Exception:
            log.exception("usage accounting failed")
        log_event(log, "llm_call", stage=stage, model=model, input_tokens=tin, output_tokens=tout,
                  cost_usd=round(cost, 6), ms=round(ms, 1), user_id=uid)

    # =========================================================== graph nodes
    def _load_memory(self, state: RAGState) -> dict[str, Any]:
        rows = self.db.get_messages(state["owner_id"], state["session_id"], limit=self.s.memory_turns * 2)
        history = [{"role": r["role"], "content": r["content"]} for r in rows]
        return {"history": history, "warnings": [], "trace": [f"Loaded {len(history)} earlier message(s) from memory."]}

    def _understand_query(self, state: RAGState) -> dict[str, Any]:
        question = state["question"].strip()
        history = state.get("history", [])
        trace = list(state.get("trace", []))
        provider = self.llm.current()

        # 1. pronoun / follow-up resolution
        standalone = question
        if history and looks_dependent(question):
            rewritten = ""
            if provider is not None:
                text, _, _ = self._llm_generate(state, build_condense_messages(question, history), "understand", 64)
                rewritten = text.strip().strip('"').splitlines()[0] if text.strip() else ""
            standalone = rewritten if 3 <= len(rewritten) <= 400 else heuristic_condense(question, history)
            trace.append(f"Follow-up resolved to standalone query: “{standalone}”")

        # 2. acronym expansion (for retrieval only)
        search_q, expansions = expand_acronyms(standalone, self.glossary.get())
        if expansions:
            trace.append("Acronyms expanded: " + ", ".join(f"{k}={v}" for k, v in expansions.items()))

        # 3. filters ("on page 4")
        filters = state.get("filters") or Filters()
        if filters.is_empty():
            filters = infer_filters(question)
            if not filters.is_empty():
                trace.append(f"Applied page filter {filters.pages[0]}-{filters.pages[1]} from the question.")  # type: ignore[index]

        # 4. decomposition: heuristic first, LLM for multi-hop questions
        sub_queries = decompose(search_q)
        if len(sub_queries) == 1 and provider is not None and looks_multihop(question):
            text, _, _ = self._llm_generate(
                state, [{"role": "system", "content": DECOMPOSE_SYSTEM}, {"role": "user", "content": search_q}],
                "understand", 160,
            )
            parts = parse_subqueries(text)
            if len(parts) >= 2:
                sub_queries = [search_q] + parts
                trace.append(f"Multi-hop question decomposed into {len(parts)} steps.")
        if len(sub_queries) > 1 and not any("Multi-hop" in t for t in trace):
            trace.append(f"Multi-part question split into {len(sub_queries)} sub-queries.")
        summary = is_summary_request(question)
        if summary:
            trace.append("Summary-style request: including opening sections of the documents.")

        # 5. cache lookup: key covers query, allowed docs, collection versions and threshold
        scope: AccessScope = state["scope"]
        threshold = float(self.thresholds.get())
        versions = {o: self.db.get_version(o) for o in scope.by_owner()}
        fkey = f"{filters.pages}|{filters.element_types}|{filters.date_from}|{filters.date_to}"
        key = cache_key(f"{standalone}|{provider.name if provider else 'extractive'}|{fkey}", scope.doc_ids, versions, threshold)
        out: dict[str, Any] = {
            "usage": state["usage"], "standalone_question": standalone, "sub_queries": sub_queries, "summary_mode": summary,
            "filters": filters, "attempts": 0, "cache_key": key, "cache_hit": False, "threshold": threshold,
            "trace": trace,
        }
        cached = self.cache.get(key)
        if cached is not None and scope.docs:
            out.update(cache_hit=True, answer=cached["answer"], sources=cached["sources"],
                       context_sources=cached["sources"], used_model=cached["used_model"] + " (cached)")
            trace.append("Answer served from cache.")
        return out

    def _retrieve(self, state: RAGState) -> dict[str, Any]:
        trace = list(state.get("trace", []))
        attempts = state.get("attempts", 0) + 1
        scope: AccessScope = state["scope"]
        filters: Filters = state.get("filters") or Filters()
        if not scope.docs:
            docs = self.db.list_documents(state["owner_id"])
            reason = "processing" if any(d["status"] in ("queued", "processing") for d in docs) else "empty"
            return {"hits": [], "attempts": attempts, "no_docs_reason": reason, "trace": trace,
                    "reranked": False, "candidates": 0}

        per_query: list[list[Hit]] = []
        reranked_all, candidates, stats = True, 0, {}
        try:
            for q in state["sub_queries"]:
                res = self.retriever.retrieve(scope, q, filters, self.s.final_k)
                per_query.append(res.hits)
                reranked_all = reranked_all and res.reranked
                candidates += res.candidates
                stats = res.stats or stats
                log_event(log, "retrieval", query_chars=len(q), candidates=res.candidates, reranked=res.reranked,
                          hits=len(res.hits), **{k: round(v, 1) for k, v in res.timings_ms.items()}, **stats)
        except Exception as exc:  # index down / embedding API failure -> degrade, never crash
            log_event(log, "retrieval_failed", logging.ERROR, error=str(exc)[:300])
            return {"hits": [], "attempts": attempts, "retrieval_error": str(exc)[:200], "trace": trace,
                    "no_docs_reason": "", "reranked": False, "candidates": 0,
                    "warnings": [*state.get("warnings", []), "The document index is temporarily unavailable."]}

        prior = state.get("hits", []) if attempts > 1 else []
        merged: dict[str, Hit] = {}
        order: list[Hit] = []
        for hits in per_query:  # every sub-query contributes its best two passages
            for h in hits[:2]:
                if h.id not in merged:
                    merged[h.id] = h
                    order.append(h)
        rest = [h for hits in per_query for h in hits[2:]] + prior
        for h in sorted(rest, key=lambda x: x.score, reverse=True):
            if h.id not in merged:
                merged[h.id] = h
                order.append(h)
        limit = self.s.final_k if len(state["sub_queries"]) == 1 else min(self.s.final_k + 3, 8)
        order.sort(key=lambda x: x.score, reverse=True)
        final = order[:limit]

        if state.get("summary_mode"):
            lead = self.retriever.leading_chunks(scope.doc_ids)
            ids = {h.id for h in final}
            final = ([h for h in lead if h.id not in ids][:4] + final)[: limit + 2]

        if self.tables is not None and attempts == 1:
            calc = answer_from_tables(state["standalone_question"], self.tables, state["owner_id"], scope.doc_ids)
            if calc is None:  # complex table question: LLM drafts SQL, run in the sandbox
                calc = answer_with_generated_sql(
                    state["standalone_question"], self.tables, state["owner_id"], self.llm.current(), scope.doc_ids
                )
            if calc is not None:
                final = [Hit(
                    id=f"calc:{calc.doc_id}", text=calc.text,
                    metadata={"doc_id": calc.doc_id, "owner_id": state["owner_id"], "filename": calc.filename,
                              "file_type": "table", "page": -1, "section": "computed result",
                              "kind": "analytics", "element_type": "table"},
                    rrf=1.0)] + final
                trace.append(f"Detected a table calculation ({calc.sql_description}) - computed exactly with SQL.")

        top = max((h.score for h in final), default=None)
        trace.append(
            f"Hybrid search (vector + BM25, RRF) over {len(scope.docs)} document(s): "
            f"{candidates} candidates → {len(final)} passage(s)"
            + (f"{' re-ranked' if reranked_all else ''}; best score {top:.2f}." if top is not None else ".")
        )
        return {"hits": final, "attempts": attempts, "reranked": reranked_all, "candidates": candidates,
                "rerank_stats": stats, "no_docs_reason": "", "retrieval_error": "", "trace": trace}

    def _alt_queries(self, state: RAGState) -> list[str]:
        base = state["standalone_question"]
        alts = []
        keywords = " ".join(tokenize(base))
        if keywords and keywords.lower() != base.lower():
            alts.append(keywords)
        raw = state["question"].strip()
        if raw.lower() != base.lower():
            alts.append(raw)
        return alts

    def _grade(self, state: RAGState) -> dict[str, Any]:
        hits = state.get("hits", [])
        if not hits:
            return {"sufficient": False, "coverage_gap": []}
        analytic = any(h.metadata.get("kind") == "analytics" for h in hits)
        if state.get("summary_mode") or analytic:
            return {"sufficient": True, "coverage_gap": []}
        trace = list(state.get("trace", []))
        ok = True
        if state.get("reranked"):
            top = max(h.score for h in hits)
            thr = state.get("threshold", self.s.rerank_min_score)
            ok = top >= thr
            trace.append(f"Evidence check: top relevance {top:.2f} {'≥' if ok else '<'} threshold {thr:.1f} → "
                         f"{'sufficient' if ok else 'weak'}.")
        else:  # no cross-encoder score: fall back to a lexical evidence check
            terms = {t for t in tokenize(state.get("standalone_question", state["question"])) if len(t) >= 3}
            if len(terms) >= 2:
                have = set()
                for h in hits:
                    have |= {w[:5] for w in tokenize(h.text)}
                cov = sum(1 for t in terms if t[:5] in have) / len(terms)  # prefix match ~ cheap stemming
                ok = cov >= self.s.min_lexical_coverage
                trace.append(f"Evidence check (no re-ranker): {cov:.0%} of the question's terms appear in the passages → "
                             f"{'sufficient' if ok else 'weak'}.")
        missing, present = year_coverage_gap(state["question"], [h.text for h in hits])
        if missing:
            trace.append(f"Coverage check: the question asks about {', '.join(map(str, missing))} but the retrieved "
                         f"passages only mention {', '.join(map(str, present)) or 'no year'}.")
        log_event(log, "grade", sufficient=ok and not missing, coverage_gap=missing)
        return {"sufficient": ok and not missing, "coverage_gap": missing, "available_years": present, "trace": trace}

    def _expand_query(self, state: RAGState) -> dict[str, Any]:
        alts = self._alt_queries(state)
        trace = list(state.get("trace", []))
        trace.append(f"Weak evidence - retrying with reformulated queries: {alts}")
        return {"sub_queries": alts, "trace": trace}

    def _no_answer(self, state: RAGState) -> dict[str, Any]:
        reason = state.get("no_docs_reason")
        gap = state.get("coverage_gap") or []
        if state.get("retrieval_error"):
            text = "I can't search your documents right now (the document index is unavailable). Please try again shortly."
        elif reason == "empty":
            text = "You have no processed documents yet. Upload a file first, then ask your question."
        elif reason == "processing":
            text = "Your documents are still being processed. Please try again in a moment."
        elif gap:
            years = ", ".join(map(str, gap))
            have = ", ".join(map(str, state.get("available_years") or []))
            text = (f"I could not find anything about {years} in your documents."
                    + (f" The most relevant passages only cover {have}." if have else ""))
        else:
            text = NO_ANSWER_TEXT
        return {"answer": text, "raw_answer": text, "sources": [], "context_sources": [], "used_model": "none"}

    def _generate(self, state: RAGState) -> dict[str, Any]:
        hits = state["hits"]
        ctx_sources = [_source_dict(i, h) for i, h in enumerate(hits, 1)]
        passages = [h.text for h in hits]
        for h in hits:
            if INJECTION_PATTERNS.search(h.text):
                log_event(log, "injection_suspected", logging.WARNING, doc_id=h.metadata.get("doc_id"), chunk=h.id)
        nonce = new_nonce()
        messages = build_messages(
            state["question"], state.get("history", [])[-self.s.memory_turns * 2:],
            [(_label(h), h.text) for h in hits], nonce,
        )
        calc = next((h.text for h in hits if h.metadata.get("kind") == "analytics"), "")
        out: dict[str, Any] = {
            "context_sources": ctx_sources, "pending_messages": messages, "pending_passages": passages,
            "pending_calc": calc, "nonce": nonce, "usage": state["usage"],
        }
        if state.get("defer_generation"):
            return out
        question = state.get("standalone_question", state["question"])
        text, model, err = self._llm_generate(state, messages)
        warnings = list(state.get("warnings", []))
        if text:
            out.update(raw_answer=text, used_model=model, llm_error="", degraded=False)
        else:
            out.update(raw_answer=self._extractive(question, passages, calc, state.get("sub_queries")), llm_error=err,
                       used_model="extractive (LLM fallback)" if err else "extractive", degraded=bool(err))
            if err:
                warnings.append("The AI model could not be used, so the most relevant passages from your documents are shown instead.")
        out["warnings"] = warnings
        return out

    @staticmethod
    def _extractive(question: str, passages: list[str], calc: str = "", sub_queries: list[str] | None = None) -> str:
        if calc:
            return f"{calc}\n\n(Exact result computed from your table [1].)"
        return compose_extractive_answer(question, passages, sub_queries=sub_queries)

    # ---- groundedness verification -------------------------------------
    def _verify_and_repair(self, state: RAGState, raw: str) -> dict[str, Any]:
        """Claim-level check of an LLM answer. Regenerates once, then trims or refuses."""
        ctx = state.get("context_sources", [])
        passages = state.get("pending_passages", [])
        model = state.get("used_model", "")
        warnings = list(state.get("warnings", []))
        out: dict[str, Any] = {"warnings": warnings, "usage": state["usage"]}
        is_llm = bool(model) and not model.startswith(("extractive", "none"))
        if not (self.s.verify_groundedness and is_llm and passages):
            answer, sources = self._finalize(raw, ctx)
            return {**out, "answer": answer, "sources": sources, "verification": {"status": "skipped"}}

        v = verify_claims(raw, passages, self.s.min_claim_support, tokenize)
        status = "ok"
        if v["unsupported"] or (v["claims"] and not v["has_citation"]):
            msgs = build_messages(
                state["question"], state.get("history", [])[-self.s.memory_turns * 2:],
                [(c["filename"], p) for c, p in zip(ctx, passages)], state.get("nonce"),
                extra_system=(
                    "Your previous draft contained statements NOT supported by the passages: "
                    + " | ".join(v["unsupported"][:3] or ["(no citations)"])
                    + f". Rewrite the answer using ONLY facts stated in the passages, cite every claim as [n], "
                      f"or reply exactly: {NO_ANSWER_TEXT}"
                ),
            )
            text2, _, err = self._llm_generate(state, msgs, "regeneration")
            if text2:
                v2 = verify_claims(text2, passages, self.s.min_claim_support, tokenize)
                if v2["ratio"] >= v["ratio"]:
                    raw, v = text2, v2
                status = "regenerated"
            if v["unsupported"]:  # still not fully grounded: keep only what the passages support
                kept = [c for c in re.split(r"\n+", raw) if c.strip()]
                bad = set(v["unsupported"])
                kept = [ln for ln in kept if not any(b in ln for b in bad)]
                if kept and any(re.search(r"\[\d+\]", ln) for ln in kept):
                    raw, status = "\n".join(kept), "trimmed"
                    warnings.append("Some statements could not be verified against your documents and were removed.")
                else:
                    raw, status = NO_ANSWER_TEXT, "refused"
                    warnings.append("The generated answer could not be verified against your documents, so I refused to answer.")
        answer, sources = self._finalize(raw, ctx)
        log_event(log, "verify", status=status, claims=v["claims"], supported=v["supported"], ratio=round(v["ratio"], 2))
        return {**out, "answer": answer, "sources": sources,
                "verification": {"status": status, "claims": v["claims"], "supported": v["supported"]}}

    def _verify(self, state: RAGState) -> dict[str, Any]:
        out = self._verify_and_repair(state, state.get("raw_answer", ""))
        self._cache_put({**state, **out})
        return out

    @staticmethod
    def _finalize(raw: str, ctx_sources: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        answer = raw.strip() or NO_ANSWER_TEXT
        if NO_ANSWER_TEXT.lower().rstrip(".") in answer.lower() and len(answer) < 160:
            return NO_ANSWER_TEXT, []
        cited = {int(n) for n in re.findall(r"\[(\d{1,3})\]", answer)}
        valid = {s["n"] for s in ctx_sources}
        used = sorted(cited & valid)
        sources = [s for s in ctx_sources if s["n"] in used] if used else ctx_sources[:3]
        return answer, sources

    def _cache_put(self, state: dict[str, Any]) -> None:
        answer = state.get("answer", "")
        if state.get("degraded") or not answer or answer == NO_ANSWER_TEXT:
            return
        if state.get("verification", {}).get("status") in ("trimmed", "refused"):
            return
        key = state.get("cache_key")
        if key:
            self.cache.put(key, {"answer": answer, "sources": state.get("sources", []),
                                 "used_model": state.get("used_model", "")},
                           state["owner_id"], [s["doc_id"] for s in state.get("sources", [])])

    def _save_memory(self, state: RAGState) -> dict[str, Any]:
        answer = state.get("answer", "")
        self.db.add_message(state["owner_id"], state["session_id"], "user", state["question"])
        self.db.add_message(state["owner_id"], state["session_id"], "assistant", answer, state.get("sources", []))
        user = self.db.get_user(state["owner_id"]) or {}
        refused = answer == NO_ANSWER_TEXT or answer.startswith(("I could not find anything", "You have no processed", "Your documents are still", "I can't search"))
        doc_ids = sorted({s["doc_id"] for s in (state.get("context_sources") or state.get("sources") or []) if s.get("doc_id")})
        try:
            self.db.add_audit(
                state["owner_id"], user.get("username", ""), "chat",
                json.dumps({"question": state["question"][:1000], "answer": answer[:2000],
                            "model": state.get("used_model", ""), "session": state["session_id"]}, ensure_ascii=False),
                doc_ids=doc_ids, refused=refused,
            )
        except Exception:
            log.exception("audit write failed")
        return {}

    # =============================================================== routing
    def _route_after_understand(self, state: RAGState) -> str:
        if state.get("cache_hit"):
            return "end" if state.get("defer_generation") else "save"
        return "retrieve"

    def _route_after_grade(self, state: RAGState) -> str:
        if state.get("sufficient"):
            return "answer"
        if state.get("hits") and state.get("attempts", 1) < 2 and self._alt_queries(state):
            return "retry"
        return "none"

    def _route_after_generate(self, state: RAGState) -> str:
        return "defer" if state.get("defer_generation") else "verify"

    def _route_terminal(self, state: RAGState) -> str:
        return "end" if state.get("defer_generation") else "save"

    # ======================================================== graph assembly
    def _timed(self, name: str, fn: Callable[[RAGState], dict[str, Any]]) -> Callable[[RAGState], dict[str, Any]]:
        def node(state: RAGState) -> dict[str, Any]:
            t0 = time.perf_counter()
            out = fn(state)
            ms = (time.perf_counter() - t0) * 1000
            timings = dict(state.get("timings") or {})
            timings[f"{name}_ms"] = timings.get(f"{name}_ms", 0.0) + ms
            out["timings"] = timings
            log_event(log, "node", node=name, ms=round(ms, 1))
            return out

        return node

    def _build_topology(self) -> dict[str, Any]:
        nodes = {
            "load_memory": self._load_memory, "understand_query": self._understand_query,
            "retrieve": self._retrieve, "grade": self._grade, "expand_query": self._expand_query,
            "generate": self._generate, "verify": self._verify, "no_answer": self._no_answer,
            "save_memory": self._save_memory,
        }
        return {
            "nodes": {k: self._timed(k, v) for k, v in nodes.items()},
            "edges": {"load_memory": "understand_query", "retrieve": "grade", "expand_query": "retrieve",
                      "verify": "save_memory", "save_memory": END},
            "conditional": {
                "understand_query": (self._route_after_understand,
                                     {"retrieve": "retrieve", "save": "save_memory", "end": END}),
                "grade": (self._route_after_grade,
                          {"retry": "expand_query", "answer": "generate", "none": "no_answer"}),
                "generate": (self._route_after_generate, {"verify": "verify", "defer": END}),
                "no_answer": (self._route_terminal, {"save": "save_memory", "end": END}),
            },
            "entry": "load_memory",
        }

    def _compile_langgraph(self) -> Any | None:
        try:
            from langgraph.graph import END as LG_END
            from langgraph.graph import START, StateGraph
        except ImportError:
            log.warning("langgraph not installed - using the built-in graph runner.")
            return None
        topo = self._topology
        g = StateGraph(RAGState)
        for name, fn in topo["nodes"].items():
            g.add_node(name, fn)
        g.add_edge(START, topo["entry"])
        sub = lambda t: LG_END if t == END else t  # noqa: E731
        for src, dst in topo["edges"].items():
            g.add_edge(src, sub(dst))
        for src, (router, mapping) in topo["conditional"].items():
            g.add_conditional_edges(src, router, {k: sub(v) for k, v in mapping.items()})
        return g.compile()

    def _run_builtin(self, state: RAGState) -> RAGState:
        topo = self._topology
        current: str = topo["entry"]
        state = dict(state)  # type: ignore[assignment]
        for _ in range(30):
            state.update(topo["nodes"][current](state))  # type: ignore[typeddict-item]
            if current in topo["conditional"]:
                router, mapping = topo["conditional"][current]
                nxt = mapping[router(state)]
            else:
                nxt = topo["edges"][current]
            if nxt == END:
                return state
            current = nxt
        raise RuntimeError("Agent graph did not terminate")

    def _invoke(self, state: RAGState) -> RAGState:
        if self._compiled is not None:
            return self._compiled.invoke(state)  # type: ignore[no-any-return]
        return self._run_builtin(state)

    # ============================================================== public API
    def _initial_state(
        self, owner_id: int, question: str, session_id: str, doc_ids: list[str] | None,
        filters: Filters | None, defer: bool,
    ) -> RAGState:
        return {
            "question": question, "owner_id": owner_id, "session_id": session_id,
            "scope": self.access.scope(owner_id, doc_ids), "filters": filters or Filters(),
            "defer_generation": defer, "hits": [], "trace": [], "timings": {}, "warnings": [],
            "usage": {"input_tokens": 0.0, "output_tokens": 0.0, "cost": 0.0},
        }

    def _metrics(self, state: RAGState, total_ms: float, answer: str) -> dict[str, float]:
        hits = state.get("hits", [])
        scores = [h.score for h in hits]
        usage = state.get("usage") or {}
        m: dict[str, float] = {
            "latency_total_ms": total_ms, "n_context": float(len(hits)),
            "n_candidates": float(state.get("candidates", 0)),
            "retries": float(max(state.get("attempts", 1) - 1, 0)),
            "answered": 0.0 if answer == NO_ANSWER_TEXT or not hits else 1.0,
            "cache_hit": 1.0 if state.get("cache_hit") else 0.0,
            "reranked": 1.0 if state.get("reranked") else 0.0,
            "llm_used": 0.0 if str(state.get("used_model", "")).startswith(("extractive", "none")) else 1.0,
            "degraded": 1.0 if state.get("degraded") else 0.0,
            "citations": float(len(re.findall(r"\[\d{1,3}\]", answer))),
            "input_tokens": float(usage.get("input_tokens", 0)), "output_tokens": float(usage.get("output_tokens", 0)),
            "cost_usd": float(usage.get("cost", 0)),
        }
        if scores:
            m["top_score"] = float(max(scores))
            m["mean_score"] = float(sum(scores) / len(scores))
        m.update({k: float(v) for k, v in (state.get("rerank_stats") or {}).items()})
        for k, v in (state.get("timings") or {}).items():
            m[k] = float(v)
        return m

    def _result(self, state: RAGState, session_id: str, question: str, total_ms: float) -> dict[str, Any]:
        answer = state.get("answer", NO_ANSWER_TEXT)
        metrics = self._metrics(state, total_ms, answer)
        self.tracker.log_query(metrics)
        log_event(log, "chat_done", user_id=state["owner_id"], total_ms=round(total_ms, 1), model=state.get("used_model", ""),
                  answered=bool(metrics["answered"]), degraded=bool(state.get("degraded")),
                  input_tokens=int(metrics["input_tokens"]), output_tokens=int(metrics["output_tokens"]),
                  cost_usd=round(metrics["cost_usd"], 6), verification=(state.get("verification") or {}).get("status"))
        return {
            "answer": answer, "sources": state.get("sources", []), "session_id": session_id,
            "standalone_question": state.get("standalone_question", question), "trace": state.get("trace", []),
            "model": state.get("used_model", ""), "metrics": {k: round(v, 2) for k, v in metrics.items()},
            "warnings": state.get("warnings", []), "degraded": bool(state.get("degraded")),
            "llm_error": state.get("llm_error", ""), "refused": answer == NO_ANSWER_TEXT,
            "verification": (state.get("verification") or {}).get("status", ""),
        }

    def chat(
        self, owner_id: int, question: str, session_id: str, doc_ids: list[str] | None = None,
        filters: Filters | None = None, return_contexts: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            state = self._invoke(self._initial_state(owner_id, question, session_id, doc_ids, filters, False))
        except Exception as exc:  # last line of defence: an answer-shaped error, never a 500
            log_event(log, "chat_failed", logging.ERROR, error=str(exc)[:300], user_id=owner_id)
            return {"answer": "Something went wrong while answering. Please try again.", "sources": [],
                    "session_id": session_id, "standalone_question": question, "trace": [], "model": "none",
                    "metrics": {}, "warnings": ["An internal error occurred."], "degraded": True,
                    "llm_error": str(exc)[:200], "refused": False, "verification": ""}
        result = self._result(state, session_id, question, (time.perf_counter() - t0) * 1000)
        if return_contexts:  # evaluation harness: full passages + their metadata, in rank order
            result["contexts"] = [h.text for h in state.get("hits", [])]
            result["context_meta"] = [dict(h.metadata) for h in state.get("hits", [])]
        return result

    def chat_stream(
        self, owner_id: int, question: str, session_id: str, doc_ids: list[str] | None = None,
        filters: Filters | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield ``meta`` -> ``token``* -> [``replace``] -> ``done`` events."""
        t0 = time.perf_counter()
        state = self._invoke(self._initial_state(owner_id, question, session_id, doc_ids, filters, True))
        yield {"event": "meta", "standalone_question": state.get("standalone_question", question),
               "trace": state.get("trace", []), "retrieved": state.get("context_sources", [])}
        if state.get("answer"):  # cache hit or no-answer path
            yield {"event": "token", "text": state["answer"]}
            update: dict[str, Any] = {}
        else:
            raw, model, err = yield from self._stream_generation(state, state.get("standalone_question", question))
            warnings = list(state.get("warnings", []))
            degraded = bool(err) and not raw
            if degraded:
                raw = self._extractive(state.get("standalone_question", question), state.get("pending_passages", []),
                                       state.get("pending_calc", ""), state.get("sub_queries"))
                model = "extractive (LLM fallback)"
                warnings.append("The AI model could not be used, so the most relevant passages from your documents are shown instead.")
                yield {"event": "token", "text": raw}
            elif not model:
                model = "extractive"
            state.update(used_model=model, llm_error=err, degraded=degraded, warnings=warnings, raw_answer=raw)  # type: ignore[typeddict-item]
            update = self._verify_and_repair(state, raw)
            if update["answer"] != raw:
                yield {"event": "replace", "text": update["answer"]}
            state.update(update)  # type: ignore[typeddict-item]
            self._cache_put(dict(state))
        self._save_memory(state)
        yield {"event": "done", **{k: v for k, v in self._result(state, session_id, question,
                                                                 (time.perf_counter() - t0) * 1000).items()
                                    if k not in ("trace", "standalone_question", "session_id")}}

    def _stream_generation(self, state: RAGState, question: str) -> Iterator[dict[str, Any]]:
        messages = state.get("pending_messages", [])
        provider = self.llm.current()
        if provider is None or not messages:
            text = self._extractive(question, state.get("pending_passages", []), state.get("pending_calc", ""),
                                    state.get("sub_queries"))
            yield {"event": "token", "text": text}
            return text, "", ""
        try:
            self.quota.check(state["owner_id"])
        except QuotaExceeded as exc:
            log_event(log, "quota_exceeded", logging.WARNING, user_id=state["owner_id"], scope=exc.scope)
            return "", provider.name, f"quota: {exc}"
        pieces: list[str] = []
        t0 = time.perf_counter()
        try:
            for piece in provider.stream(messages):
                pieces.append(piece)
                yield {"event": "token", "text": piece}
        except LLMError as exc:
            log_event(log, "llm_error", logging.ERROR, stage="generation", model=provider.name,
                      error=str(exc)[:300], user_id=state["owner_id"])
            if pieces:  # keep what was already shown
                note = "\n\n_(generation was interrupted)_"
                yield {"event": "token", "text": note}
                return "".join(pieces) + note, provider.name, str(exc)
            return "", provider.name, str(exc)
        text = "".join(pieces)
        if not text.strip():
            return "", provider.name, "the model returned an empty answer"
        self._meter(state, "generation", provider.name, messages, text, (time.perf_counter() - t0) * 1000)
        return text, provider.name, ""
