"""In-memory incremental Okapi BM25 index (one per user) for keyword search."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from collections.abc import Callable, Iterable

from .embeddings import _TOKEN

STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in "
    "into is it its me my of on or our please should so than that the their them then there these "
    "they this to was we were what when where which who whom why will with would you your tell "
    "about give show find list".split()
)


_FY_TOKEN = re.compile(r"^(?:fy|cy)(\d{4}|\d{2})$")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stopwords; ``fy2022`` / ``fy22`` also yield ``2022``."""
    out: list[str] = []
    for t in _TOKEN.findall(text.lower().replace("_", " ")):
        if t in STOPWORDS or not (len(t) > 1 or t.isdigit()):
            continue
        out.append(t)
        m = _FY_TOKEN.match(t)
        if m:
            y = m.group(1)
            out.append(y if len(y) == 4 else ("20" + y if int(y) < 70 else "19" + y))
    return out


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._postings: dict[str, dict[str, int]] = {}
        self._doc_terms: dict[str, Counter[str]] = {}
        self._doc_len: dict[str, int] = {}
        self._chunk_doc: dict[str, str] = {}  # chunk id -> document id
        self._total_len = 0
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._doc_len)

    def add(self, chunk_id: str, doc_id: str, text: str) -> None:
        with self._lock:
            if chunk_id in self._doc_len:
                self._remove_chunk(chunk_id)
            terms = Counter(tokenize(text))
            length = sum(terms.values())
            self._doc_terms[chunk_id] = terms
            self._doc_len[chunk_id] = length
            self._chunk_doc[chunk_id] = doc_id
            self._total_len += length
            for term, tf in terms.items():
                self._postings.setdefault(term, {})[chunk_id] = tf

    def _remove_chunk(self, chunk_id: str) -> None:
        terms = self._doc_terms.pop(chunk_id, None)
        if terms is None:
            return
        for term in terms:
            posting = self._postings.get(term)
            if posting is not None:
                posting.pop(chunk_id, None)
                if not posting:
                    del self._postings[term]
        self._total_len -= self._doc_len.pop(chunk_id, 0)
        self._chunk_doc.pop(chunk_id, None)

    def remove_document(self, doc_id: str) -> int:
        with self._lock:
            ids = [c for c, d in self._chunk_doc.items() if d == doc_id]
            for c in ids:
                self._remove_chunk(c)
            return len(ids)

    def search(
        self, query: str, k: int, doc_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:
        q_terms = list(dict.fromkeys(tokenize(query)))
        if not q_terms:
            return []
        with self._lock:
            n = len(self._doc_len)
            if n == 0:
                return []
            avg_len = (self._total_len / n) or 1.0
            scores: dict[str, float] = {}
            for term in q_terms:
                posting = self._postings.get(term)
                if not posting:
                    continue
                df = len(posting)
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                for cid, tf in posting.items():
                    if doc_ids is not None and self._chunk_doc[cid] not in doc_ids:
                        continue
                    dl = self._doc_len[cid]
                    denom = tf + self.k1 * (1 - self.b + self.b * dl / avg_len)
                    scores[cid] = scores.get(cid, 0.0) + idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:k]


class IndexRegistry:
    """In-memory fallback keyword index (one :class:`BM25Index` per user), built
    lazily from the vector store. ``loader(owner_id)`` yields
    ``(chunk_id, doc_id, search_text)``. Single-process only."""

    def __init__(
        self, loader: Callable[[int], Iterable[tuple[str, str, str]]]
    ) -> None:
        self._loader = loader
        self._indexes: dict[int, BM25Index] = {}
        self._lock = threading.Lock()

    def get(self, owner_id: int) -> BM25Index:
        with self._lock:
            idx = self._indexes.get(owner_id)
            if idx is not None:
                return idx
            idx = BM25Index()
            # Register before loading so concurrent ingestion adds to this index.
            self._indexes[owner_id] = idx
        for chunk_id, doc_id, text in self._loader(owner_id):
            idx.add(chunk_id, doc_id, text)
        return idx

    def add_chunks(self, owner_id: int, items: Iterable[tuple[str, str, str]]) -> None:
        with self._lock:
            idx = self._indexes.get(owner_id)
        if idx is None:
            return  # will be built from the vector store on first use
        for chunk_id, doc_id, text in items:
            idx.add(chunk_id, doc_id, text)

    def remove_document(self, owner_id: int, doc_id: str) -> None:
        with self._lock:
            idx = self._indexes.get(owner_id)
        if idx is not None:
            idx.remove_document(doc_id)

    def drop_owner(self, owner_id: int) -> None:
        with self._lock:
            self._indexes.pop(owner_id, None)

    def search(
        self, owner_id: int, query: str, k: int, doc_ids: set[str] | None = None
    ) -> list[tuple[str, float]]:
        return self.get(owner_id).search(query, k, doc_ids)
