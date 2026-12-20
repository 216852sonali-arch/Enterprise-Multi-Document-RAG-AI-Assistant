"""Zero-cost, zero-latency answer composer used when no LLM is available.

It selects the sentences of the retrieved passages that best match the query and
returns them with citations. It cannot hallucinate because it only quotes."""

from __future__ import annotations

import math
import re

from ..retrieval.bm25 import tokenize

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[\(])|\n+")


_BOILERPLATE = re.compile(r"\bpage\s+\d+\s+of\s+\d+\b|\ball rights reserved\b", re.I)


def split_sentences(text: str) -> list[str]:
    parts = [re.sub(r"^[-*\u2022]\s+", "", p.strip()) for p in _SENT_SPLIT.split(text)]
    return [p[:420] for p in parts if len(p) >= 25 and not _BOILERPLATE.search(p)]


def compose_extractive_answer(
    question: str, passages: list[str], max_sentences: int = 5, sub_queries: list[str] | None = None
) -> str:
    """``passages[i]`` is cited as ``[i+1]``. For multi-part questions every sub-query contributes its best sentences."""
    if sub_queries and len(sub_queries) > 1:
        picked: dict[tuple[int, int], str] = {}
        for sq in sub_queries[1:] or sub_queries:
            for pi, si, sent in _best_sentences(sq, passages, 2):
                picked[(pi, si)] = sent
        for pi, si, sent in _best_sentences(sub_queries[0], passages, 2):
            picked.setdefault((pi, si), sent)
        if picked:
            lines = [f"- {sent} [{pi + 1}]" for (pi, si), sent in sorted(picked.items())][: max_sentences + 3]
            return "Based on your documents:\n" + "\n".join(lines)
    return _compose_single(question, passages, max_sentences)


def _best_sentences(query: str, passages: list[str], n: int) -> list[tuple[int, int, str]]:
    q_terms = set(tokenize(query))
    scored = []
    for pi, passage in enumerate(passages):
        for si, sent in enumerate(split_sentences(passage)):
            hit = len(q_terms & set(tokenize(sent)))
            if hit:
                scored.append((hit / (len(q_terms) or 1) + 0.05 / (pi + 1), pi, si, sent))
    return [(pi, si, sent) for _, pi, si, sent in sorted(scored, key=lambda t: -t[0])[:n]]


def _compose_single(question: str, passages: list[str], max_sentences: int = 5) -> str:
    q_terms = set(tokenize(question))
    candidates: list[tuple[int, int, str, set[str]]] = []
    for pi, passage in enumerate(passages):
        for si, sent in enumerate(split_sentences(passage)):
            terms = set(tokenize(sent))
            if terms:
                candidates.append((pi, si, sent, terms))

    # Rare query terms (e.g. an ID or a number) matter more than common ones.
    n = max(len(candidates), 1)
    weight = {
        t: 1.0 + math.log(n / (1 + sum(1 for c in candidates if t in c[3]))) for t in q_terms
    }
    total_w = sum(weight.values()) or 1.0

    # With enough candidates, a query term found in only 1-2 sentences (an ID, a
    # name, a figure) is a precise anchor: answer from the sentences that contain it.
    rare: set[str] = set()
    if len(candidates) >= 8:
        for t in q_terms:
            df = sum(1 for c in candidates if t in c[3])
            if 0 < df <= 2:
                rare.add(t)

    scored: list[tuple[float, int, int, str]] = []
    for pi, si, sent, terms in candidates:
        hit_w = sum(weight[t] for t in q_terms & terms)
        if q_terms and hit_w == 0:
            continue
        if rare and not (terms & rare):
            continue
        scored.append((hit_w / total_w + 0.05 / (pi + 1), pi, si, sent))

    if not scored:
        # Nothing matched lexically: show the opening of the best passage.
        if not passages:
            return ""
        sents = split_sentences(passages[0])[:3] or [passages[0][:400]]
        return "Most relevant excerpt:\n" + "\n".join(f"- {s} [1]" for s in sents)
    best = max(sc[0] for sc in scored)
    top = sorted((sc for sc in scored if sc[0] >= 0.35 * best), key=lambda t: -t[0])[:max_sentences]
    top.sort(key=lambda t: (t[1], t[2]))  # reading order
    lines = [f"- {s} [{pi + 1}]" for _, pi, _, s in top]
    return "Based on your documents:\n" + "\n".join(lines)
