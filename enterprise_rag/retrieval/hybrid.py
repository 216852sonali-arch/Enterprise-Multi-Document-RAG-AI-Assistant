"""Hybrid retrieval: dense (Chroma) + sparse (BM25) fused with Reciprocal Rank
Fusion, then re-ranked by a cross-encoder."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from ..ingestion.chunking import search_text
from .embeddings import Embedder
from .access import AccessScope, Filters
from .reranker import CrossEncoderReranker, score_stats
from .vector_store import VectorStore


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict[str, Any]
    rrf: float = 0.0
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rerank: float | None = None

    @property
    def score(self) -> float:
        """Comparable relevance: cross-encoder logit when available, else RRF."""
        return self.rerank if self.rerank is not None else self.rrf


@dataclass
class RetrievalResult:
    hits: list[Hit] = field(default_factory=list)
    candidates: int = 0
    reranked: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)
    stats: dict[str, float] = field(default_factory=dict)


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60, weights: list[float] | None = None
) -> dict[str, float]:
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + w / (k + rank)
    return fused


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: VectorStore,
        indexes: Any,  # FTSKeywordIndex | IndexRegistry
        reranker: CrossEncoderReranker,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.indexes = indexes
        self.reranker = reranker

    def retrieve(
        self,
        scope: AccessScope,
        query: str,
        filters: Filters | None = None,
        final_k: int | None = None,
        use_vector: bool = True,
        use_bm25: bool = True,
        use_rerank: bool = True,
    ) -> RetrievalResult:
        s = self.settings
        final_k = final_k or s.final_k
        if not scope.docs:  # nothing readable -> never touch the stores
            return RetrievalResult()
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        doc_ids = scope.doc_ids
        post_filter = filters is not None and not filters.is_empty()

        vector_hits = []
        if use_vector:
            qvec = self.embedder.embed_query(query)
            vector_hits = self.store.query(qvec, s.top_k_vector, doc_ids, filters)
        timings["vector_ms"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        bm25_ranked: list[tuple[str, float]] = []
        if use_bm25:
            fetch = s.top_k_bm25 * (3 if post_filter else 1)
            for owner, ids in scope.by_owner().items():
                bm25_ranked += self.indexes.search(owner, query, fetch, set(ids))
            bm25_ranked.sort(key=lambda kv: kv[1], reverse=True)
            bm25_ranked = bm25_ranked[:fetch]
        timings["bm25_ms"] = (time.perf_counter() - t1) * 1000

        hits: dict[str, Hit] = {}
        for rank, vh in enumerate(vector_hits, start=1):
            hits[vh.id] = Hit(vh.id, vh.text, vh.metadata, vector_rank=rank)
        missing = [cid for cid, _ in bm25_ranked if cid not in hits]
        fetched = {vh.id: vh for vh in self.store.get_by_ids(missing)} if missing else {}
        kept_bm25: list[str] = []
        for cid, _score in bm25_ranked:
            vh = fetched.get(cid)
            meta = hits[cid].metadata if cid in hits else (vh.metadata if vh else None)
            if meta is None or meta.get("doc_id") not in scope.docs:  # RBAC re-check, defence in depth
                continue
            if post_filter and filters is not None and not filters.matches(meta):
                continue
            if cid not in hits and vh is not None:
                hits[cid] = Hit(vh.id, vh.text, vh.metadata)
            kept_bm25.append(cid)
        kept_bm25 = kept_bm25[: s.top_k_bm25]
        for rank, cid in enumerate(kept_bm25, start=1):
            hits[cid].bm25_rank = rank

        fused = reciprocal_rank_fusion([[h.id for h in vector_hits], kept_bm25], k=s.rrf_k)
        for cid, score in fused.items():
            if cid in hits:
                hits[cid].rrf = score
        ordered = sorted(hits.values(), key=lambda h: h.rrf, reverse=True)
        candidates = ordered[: s.rerank_candidates]
        n_candidates = len(candidates)

        reranked = False
        stats: dict[str, float] = {}
        t2 = time.perf_counter()
        if use_rerank and self.reranker.active and candidates:
            scores = self.reranker.score(query, [search_text(h.text, h.metadata) for h in candidates])
            if scores is not None:
                for h, sc in zip(candidates, scores):
                    h.rerank = sc
                before = {h.id: i for i, h in enumerate(candidates)}
                candidates.sort(key=lambda h: (h.rerank if h.rerank is not None else -1e9), reverse=True)
                stats = score_stats(scores, [before[h.id] for h in candidates])
                reranked = True
        timings["rerank_ms"] = (time.perf_counter() - t2) * 1000
        timings["retrieve_total_ms"] = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            hits=candidates[:final_k], candidates=n_candidates, reranked=reranked,
            timings_ms=timings, stats=stats,
        )

    def leading_chunks(
        self, doc_ids: list[str], per_doc: int = 2, max_docs: int = 4
    ) -> list[Hit]:
        """First chunks of each document - used for 'summarise this' requests."""
        ids = [f"{d}:{i}" for d in doc_ids[:max_docs] for i in range(per_doc)]
        return [Hit(h.id, h.text, h.metadata) for h in self.store.get_by_ids(ids)]
