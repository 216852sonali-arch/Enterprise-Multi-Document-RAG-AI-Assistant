"""Evaluation library: golden-set schema, retrieval metrics (Recall@k, MRR), refusal accuracy,
offline heuristic answer metrics and threshold gating. Pure functions, no network."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agent.prompts import NO_ANSWER_TEXT, verify_claims
from .retrieval.bm25 import tokenize

CASE_TYPES = ("exact_lookup", "table_math", "multi_hop", "unanswerable")
REFUSAL_PREFIXES = (
    NO_ANSWER_TEXT, "I could not find anything", "You have no processed", "Your documents are still", "I can't search",
)

DEFAULT_THRESHOLDS = {
    "faithfulness": 0.90,
    "context_precision": 0.70,
    "answer_relevancy": 0.80,
    "refusal_accuracy": 1.00,
}


def validate_case(c: dict[str, Any]) -> list[str]:
    """Return a list of schema problems (empty = valid)."""
    errs: list[str] = []
    for k in ("id", "type", "question"):
        if not isinstance(c.get(k), str) or not c[k].strip():
            errs.append(f"missing/invalid '{k}'")
    t = c.get("type")
    if t not in CASE_TYPES:
        errs.append(f"type must be one of {CASE_TYPES}")
    must_refuse = bool(c.get("must_refuse", False))
    if t == "unanswerable" and not must_refuse:
        errs.append("unanswerable cases need must_refuse=true")
    if t != "unanswerable" and must_refuse:
        errs.append("only unanswerable cases may set must_refuse=true")
    if not must_refuse:
        if not c.get("expected_docs"):
            errs.append("answerable cases need expected_docs")
        if not (c.get("expected_terms") or c.get("expected_answer")):
            errs.append("answerable cases need expected_terms or expected_answer")
        for ev in c.get("expected_pages", []):
            if not isinstance(ev, dict) or "doc" not in ev or not isinstance(ev.get("pages", []), list):
                errs.append("expected_pages items look like {'doc': 'x.pdf', 'pages': [1, 2]}")
                break
    if t == "multi_hop" and len(c.get("expected_docs", [])) + len(c.get("expected_pages", [])) < 2:
        errs.append("multi_hop cases need evidence from at least two places (docs or pages)")
    if t == "table_math" and c.get("numeric_tolerance") is None and not c.get("expected_terms"):
        errs.append("table_math cases need numeric_tolerance or expected_terms")
    return errs


def load_golden(path: str | Path) -> list[dict[str, Any]]:
    cases = []
    seen: set[str] = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        c = json.loads(line)
        errs = validate_case(c)
        if c.get("id") in seen:
            errs.append("duplicate id")
        seen.add(c.get("id", ""))
        if errs:
            raise ValueError(f"{path}:{n}: " + "; ".join(errs))
        cases.append(c)
    return cases


def evidence_items(case: dict[str, Any]) -> list[tuple[str, tuple[int, ...]]]:
    """Normalise a case's expected evidence to ``[(filename, pages)]`` (pages empty = whole document)."""
    items = [(e["doc"], tuple(int(p) for p in e.get("pages", []))) for e in case.get("expected_pages", [])]
    covered = {d for d, _ in items}
    items += [(d, ()) for d in case.get("expected_docs", []) if d not in covered]
    return items


def chunk_matches(meta: dict[str, Any], evidence: tuple[str, tuple[int, ...]]) -> bool:
    doc, pages = evidence
    if meta.get("filename") != doc:
        return False
    if not pages:
        return True
    lo = int(meta.get("page", -1))
    hi = int(meta.get("page_end", lo))
    return any(lo <= p <= hi for p in pages)


def retrieval_metrics(
    cases: list[dict[str, Any]],
    retrieve_fn: Callable[[str], list[dict[str, Any]]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Recall@k and MRR against ``expected_pages`` - independent of generation.

    ``retrieve_fn(question)`` returns chunk metadata dicts in rank order. Recall@k is the share of a
    case's expected evidence items found in the top k (so multi-hop cases need *all* their evidence).
    """
    answerable = [c for c in cases if not c.get("must_refuse")]
    recalls = {k: [] for k in ks}
    rr: list[float] = []
    per_case = []
    for c in answerable:
        metas = retrieve_fn(c["question"])
        ev = evidence_items(c)
        first = None
        for rank, m in enumerate(metas, 1):
            if any(chunk_matches(m, e) for e in ev):
                first = rank
                break
        rr.append(1.0 / first if first else 0.0)
        for k in ks:
            found = sum(1 for e in ev if any(chunk_matches(m, e) for m in metas[:k]))
            recalls[k].append(found / len(ev) if ev else 0.0)
        per_case.append({"id": c["id"], "type": c["type"], "first_relevant_rank": first})
    n = max(len(answerable), 1)
    out: dict[str, Any] = {f"recall@{k}": sum(v) / n for k, v in recalls.items()}
    out["mrr"] = sum(rr) / n
    out["n_cases"] = len(answerable)
    out["per_case"] = per_case
    return out


def is_refusal(answer: str) -> bool:
    return answer.strip().startswith(REFUSAL_PREFIXES) or NO_ANSWER_TEXT.rstrip(".").lower() in answer.lower()[:200]


def refusal_accuracy(cases: list[dict[str, Any]], answers: dict[str, str]) -> dict[str, Any]:
    """Correct decision = refuse exactly the ``must_refuse`` questions (both directions count)."""
    wrong = [c["id"] for c in cases if is_refusal(answers.get(c["id"], "")) != bool(c.get("must_refuse"))]
    return {"refusal_accuracy": 1.0 - len(wrong) / max(len(cases), 1), "refusal_errors": wrong}


# ------------------------------------------------------------------ offline answer-quality proxies
def _numbers(text: str) -> list[float]:
    out = []
    for m in re.findall(r"-?\d[\d,]*\.?\d*", text):
        try:
            out.append(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def answer_relevancy_heuristic(case: dict[str, Any], answer: str) -> float:
    """Share of expected terms present; table-math cases compare numbers within the tolerance."""
    low = answer.lower()
    tol = case.get("numeric_tolerance")
    if case["type"] == "table_math" and tol is not None and case.get("expected_answer") not in (None, ""):
        want = _numbers(str(case["expected_answer"]))
        have = _numbers(answer)
        return 1.0 if want and all(any(abs(h - w) <= tol for h in have) for w in want) else 0.0
    terms = case.get("expected_terms") or [case.get("expected_answer", "")]
    terms = [t for t in terms if t]
    return sum(1 for t in terms if str(t).lower() in low) / len(terms) if terms else 0.0


def faithfulness_heuristic(answer: str, contexts: list[str], min_support: float) -> float:
    """Share of the answer's claims whose content words (and numbers) occur in the retrieved contexts."""
    if not contexts:
        return 0.0
    v = verify_claims(answer, contexts, min_support, tokenize)
    return float(v["ratio"])


def context_precision_ap(context_meta: list[dict[str, Any]], case: dict[str, Any]) -> float:
    """Rank-weighted precision of the retrieved contexts (the idea behind RAGAS context precision)."""
    ev = evidence_items(case)
    hits, total = 0, 0.0
    for i, m in enumerate(context_meta, 1):
        if any(chunk_matches(m, e) for e in ev):
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def parse_thresholds(spec: str | None, base: dict[str, float] | None = None) -> dict[str, float]:
    out = dict(DEFAULT_THRESHOLDS if base is None else base)
    for part in (spec or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


def gate(metrics: dict[str, float], thresholds: dict[str, float]) -> tuple[bool, list[str]]:
    failures = [f"{k}: {metrics.get(k, 0.0):.3f} < {t:.3f}" for k, t in thresholds.items() if metrics.get(k, 0.0) + 1e-9 < t]
    return not failures, failures
