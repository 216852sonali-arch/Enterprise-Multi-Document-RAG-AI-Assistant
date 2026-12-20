"""Vector stores: ChromaDB (persistent, default) and an in-memory test double."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .access import Filters

log = logging.getLogger(__name__)


@dataclass
class VectorHit:
    id: str
    text: str
    metadata: dict[str, Any]
    distance: float


class VectorStore(Protocol):
    def upsert(
        self, ids: list[str], embeddings: list[list[float]], texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None: ...

    def query(
        self, embedding: list[float], k: int, doc_ids: list[str], filters: Filters | None = None
    ) -> list[VectorHit]: ...

    def get_calibration(self) -> dict[str, Any]: ...

    def set_calibration(self, data: dict[str, Any]) -> bool: ...

    def get_by_ids(self, ids: list[str]) -> list[VectorHit]: ...

    def delete_document(self, doc_id: str) -> None: ...

    def iter_owner(
        self, owner_id: int, batch: int = 2000
    ) -> Iterator[list[tuple[str, str, dict[str, Any]]]]: ...

    def count(self) -> int: ...


def build_where(doc_ids: list[str], f: Filters | None) -> dict[str, Any]:
    """RBAC + pre-filter clause. ``doc_id $in allowed`` is *always* present, so a query can
    never see a chunk of a document the caller is not allowed to read."""
    clauses: list[dict[str, Any]] = [{"doc_id": {"$in": list(doc_ids)}}]
    if f is not None:
        if f.pages:
            # a chunk spans [page, page_end]; keep it when that range overlaps the requested pages
            clauses += [{"page": {"$lte": f.pages[1]}}, {"page_end": {"$gte": f.pages[0]}}]
        if f.element_types:
            clauses.append({"element_type": {"$in": list(f.element_types)}})
        if f.date_from:
            clauses.append({"doc_day": {"$gte": f.date_from}})
        if f.date_to:
            clauses.append({"doc_day": {"$lte": f.date_to}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _clean_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Chroma only accepts str/int/float/bool metadata values."""
    out: dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            continue
        out[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out


class ChromaStore:
    """ChromaDB collection. Embedded (``path``) or a remote Chroma server (``host``)."""

    def __init__(
        self,
        path: Path | None,
        collection: str,
        host: str | None = None,
        port: int = 8000,
        token: str = "",
        ssl: bool = False,
    ) -> None:
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:
            raise RuntimeError("chromadb is not installed. Run: pip install -r requirements.txt") from exc
        if host:
            self._client = chromadb.HttpClient(
                host=host,
                port=port,
                ssl=ssl,
                headers={"Authorization": f"Bearer {token}"} if token else None,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            assert path is not None
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
            )
        self._col = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )
        self.collection_name = collection

    def upsert(
        self, ids: list[str], embeddings: list[list[float]], texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not ids:
            return
        self._col.upsert(
            ids=ids,
            embeddings=embeddings,  # type: ignore[arg-type]
            documents=texts,
            metadatas=[_clean_meta(m) for m in metadatas],  # type: ignore[arg-type]
        )

    def query(
        self, embedding: list[float], k: int, doc_ids: list[str], filters: Filters | None = None
    ) -> list[VectorHit]:
        if not doc_ids:
            return []
        where = build_where(doc_ids, filters)
        n = k
        while n >= 1:
            try:
                res = self._col.query(
                    query_embeddings=[embedding],  # type: ignore[arg-type]
                    n_results=n,
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
                break
            except Exception as exc:  # fewer matches than n_results on some versions
                log.debug("chroma query with n=%s failed (%s); retrying smaller", n, exc)
                n //= 2
        else:
            return []
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        return [
            VectorHit(i, d or "", dict(m or {}), float(dist))
            for i, d, m, dist in zip(ids, docs, metas, dists)
        ]

    def get_by_ids(self, ids: list[str]) -> list[VectorHit]:
        if not ids:
            return []
        res = self._col.get(ids=ids, include=["documents", "metadatas"])
        return [
            VectorHit(i, d or "", dict(m or {}), 0.0)
            for i, d, m in zip(res.get("ids") or [], res.get("documents") or [], res.get("metadatas") or [])
        ]

    def delete_document(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})

    def iter_owner(
        self, owner_id: int, batch: int = 2000
    ) -> Iterator[list[tuple[str, str, dict[str, Any]]]]:
        offset = 0
        while True:
            res = self._col.get(
                where={"owner_id": owner_id},
                include=["documents", "metadatas"],
                limit=batch,
                offset=offset,
            )
            ids = res.get("ids") or []
            if not ids:
                return
            yield [
                (i, d or "", dict(m or {}))
                for i, d, m in zip(ids, res.get("documents") or [], res.get("metadatas") or [])
            ]
            offset += len(ids)
            if len(ids) < batch:
                return

    def count(self) -> int:
        return int(self._col.count())

    def ping(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False

    # ------- per-collection calibration (stored in the Chroma collection metadata)
    def get_calibration(self) -> dict[str, Any]:
        try:
            md = self._client.get_collection(self.collection_name).metadata or {}
            raw = md.get("calibration")
            return json.loads(raw) if raw else {}
        except Exception:
            return {}

    def set_calibration(self, data: dict[str, Any]) -> bool:
        try:
            md = dict(self._client.get_collection(self.collection_name).metadata or {})
            md["calibration"] = json.dumps(data)
            try:
                self._col.modify(metadata=md)
            except Exception:  # some versions reject re-sending hnsw:* keys
                self._col.modify(metadata={k: v for k, v in md.items() if not k.startswith("hnsw:")})
            return True
        except Exception as exc:
            log.warning("could not store calibration in Chroma collection metadata: %s", exc)
            return False


class InMemoryStore:
    """Exact cosine search with numpy. Used by the unit tests / quick demos."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[np.ndarray, str, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def upsert(
        self, ids: list[str], embeddings: list[list[float]], texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        with self._lock:
            for i, e, t, m in zip(ids, embeddings, texts, metadatas):
                self._rows[i] = (np.asarray(e, dtype="float32"), t, _clean_meta(m))

    def get_calibration(self) -> dict[str, Any]:
        return dict(getattr(self, "_calibration", {}))

    def set_calibration(self, data: dict[str, Any]) -> bool:
        self._calibration = dict(data)
        return True

    def query(
        self, embedding: list[float], k: int, doc_ids: list[str], filters: Filters | None = None
    ) -> list[VectorHit]:
        if not doc_ids:
            return []
        allowed = set(doc_ids)
        q = np.asarray(embedding, dtype="float32")
        with self._lock:
            rows = [
                (i, v, t, m)
                for i, (v, t, m) in self._rows.items()
                if m.get("doc_id") in allowed and (filters is None or filters.matches(m))
            ]
        if not rows:
            return []
        mat = np.stack([r[1] for r in rows])
        sims = mat @ q
        order = np.argsort(-sims)[:k]
        return [VectorHit(rows[j][0], rows[j][2], dict(rows[j][3]), float(1.0 - sims[j])) for j in order]

    def get_by_ids(self, ids: list[str]) -> list[VectorHit]:
        with self._lock:
            return [
                VectorHit(i, self._rows[i][1], dict(self._rows[i][2]), 0.0)
                for i in ids
                if i in self._rows
            ]

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            for i in [i for i, (_, _, m) in self._rows.items() if m.get("doc_id") == doc_id]:
                del self._rows[i]

    def iter_owner(
        self, owner_id: int, batch: int = 2000
    ) -> Iterator[list[tuple[str, str, dict[str, Any]]]]:
        with self._lock:
            items = [(i, t, dict(m)) for i, (_, t, m) in self._rows.items() if m.get("owner_id") == owner_id]
        for s in range(0, len(items), batch):
            yield items[s : s + batch]

    def count(self) -> int:
        return len(self._rows)

    def ping(self) -> bool:
        return True


def make_store(settings: Any, embedder_name: str) -> VectorStore:
    if settings.vector_backend.lower() == "memory":
        return InMemoryStore()
    name = f"rag_chunks_{embedder_name}"
    if settings.vector_backend.lower() == "chroma_http":
        return ChromaStore(
            None, name, host=settings.chroma_host, port=settings.chroma_port,
            token=settings.chroma_token, ssl=settings.chroma_ssl,
        )
    return ChromaStore(settings.chroma_path, collection=name)
