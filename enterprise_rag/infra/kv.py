"""Shared key-value layer: Redis in production, in-process memory for dev/tests.

Everything that must be consistent across API workers - rate limits, answer cache,
token quotas, cache-invalidation indexes - goes through this interface. The
in-memory implementation is refused when ``API_WORKERS > 1`` (see ``Services``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from typing import Any, Protocol

log = logging.getLogger(__name__)


class KV(Protocol):
    kind: str

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, ttl: int | None = None) -> None: ...
    def delete(self, *keys: str) -> None: ...
    def incrby(self, key: str, amount: int = 1, ttl: int | None = None) -> int: ...
    def sadd(self, key: str, member: str, ttl: int | None = None) -> None: ...
    def smembers(self, key: str) -> set[str]: ...
    def ping(self) -> bool: ...


class MemoryKV:
    kind = "memory"

    def __init__(self) -> None:
        self._d: dict[str, tuple[float | None, Any]] = {}
        self._lock = threading.Lock()

    def _live(self, key: str) -> Any | None:
        item = self._d.get(key)
        if item is None:
            return None
        exp, val = item
        if exp is not None and exp < time.monotonic():
            del self._d[key]
            return None
        return val

    def get(self, key: str) -> str | None:
        with self._lock:
            v = self._live(key)
            return v if isinstance(v, str) else None

    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        with self._lock:
            self._d[key] = (time.monotonic() + ttl if ttl else None, value)

    def delete(self, *keys: str) -> None:
        with self._lock:
            for k in keys:
                self._d.pop(k, None)

    def incrby(self, key: str, amount: int = 1, ttl: int | None = None) -> int:
        with self._lock:
            cur = self._live(key)
            new = (int(cur) if cur is not None else 0) + amount
            exp = self._d[key][0] if key in self._d else (time.monotonic() + ttl if ttl else None)
            self._d[key] = (exp, str(new))
            return new

    def sadd(self, key: str, member: str, ttl: int | None = None) -> None:
        with self._lock:
            cur = self._live(key)
            members = cur if isinstance(cur, set) else set()
            members.add(member)
            exp = self._d[key][0] if key in self._d else (time.monotonic() + ttl if ttl else None)
            self._d[key] = (exp, members)

    def smembers(self, key: str) -> set[str]:
        with self._lock:
            cur = self._live(key)
            return set(cur) if isinstance(cur, set) else set()

    def ping(self) -> bool:
        return True


class RedisKV:
    kind = "redis"

    def __init__(self, url: str, client: Any = None) -> None:
        if client is None:
            import redis

            client = redis.Redis.from_url(url, decode_responses=True, socket_timeout=3, socket_connect_timeout=3)
        self._r = client

    def get(self, key: str) -> str | None:
        v = self._r.get(key)
        return None if v is None else str(v)

    def set(self, key: str, value: str, ttl: int | None = None) -> None:
        self._r.set(key, value, ex=ttl)

    def delete(self, *keys: str) -> None:
        if keys:
            self._r.delete(*keys)

    def incrby(self, key: str, amount: int = 1, ttl: int | None = None) -> int:
        n = int(self._r.incrby(key, amount))
        if ttl and n == amount:  # first write: start the expiry clock
            self._r.expire(key, ttl)
        return n

    def sadd(self, key: str, member: str, ttl: int | None = None) -> None:
        self._r.sadd(key, member)
        if ttl:
            self._r.expire(key, ttl)

    def smembers(self, key: str) -> set[str]:
        return {str(m) for m in self._r.smembers(key)}

    def ping(self) -> bool:
        try:
            return bool(self._r.ping())
        except Exception:
            return False


def make_kv(redis_url: str) -> KV:
    return RedisKV(redis_url) if redis_url else MemoryKV()


# --------------------------------------------------------------------------- helpers
class RateLimiter:
    """Fixed-window limiter shared by all workers (Redis INCR + EXPIRE)."""

    def __init__(self, kv: KV, limit: int, window: int = 60) -> None:
        self.kv, self.limit, self.window = kv, limit, window

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        bucket = int(time.time() // self.window)
        try:
            return self.kv.incrby(f"rl:{key}:{bucket}", 1, self.window + 1) <= self.limit
        except Exception:  # never take the API down because Redis blipped
            log.warning("rate limiter backend error - allowing request")
            return True


def cache_key(query: str, allowed_doc_ids: list[str], versions: dict[int, int], threshold: float) -> str:
    """Stable hash of everything that can change an answer."""
    payload = json.dumps(
        {"q": query.strip().lower(), "docs": sorted(allowed_doc_ids),
         "v": sorted(versions.items()), "t": round(threshold, 3)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class AnswerCache:
    """Answer cache with GDPR-friendly invalidation (per document and per user)."""

    def __init__(self, kv: KV, ttl: int) -> None:
        self.kv, self.ttl = kv, ttl

    def get(self, key: str) -> dict[str, Any] | None:
        if self.ttl <= 0:
            return None
        try:
            raw = self.kv.get(f"ans:{key}")
            return json.loads(raw) if raw else None
        except Exception:
            return None

    def put(self, key: str, value: dict[str, Any], user_id: int, doc_ids: list[str]) -> None:
        if self.ttl <= 0:
            return
        try:
            self.kv.set(f"ans:{key}", json.dumps(value), self.ttl)
            self.kv.sadd(f"ansidx:user:{user_id}", key, self.ttl * 2)
            for d in set(doc_ids):
                self.kv.sadd(f"ansidx:doc:{d}", key, self.ttl * 2)
        except Exception:
            log.warning("answer cache write failed")

    def invalidate_doc(self, doc_id: str) -> int:
        return self._purge(f"ansidx:doc:{doc_id}")

    def invalidate_user(self, user_id: int) -> int:
        return self._purge(f"ansidx:user:{user_id}")

    def _purge(self, index_key: str) -> int:
        keys = self.kv.smembers(index_key)
        if keys:
            self.kv.delete(*[f"ans:{k}" for k in keys])
        self.kv.delete(index_key)
        return len(keys)


class QuotaExceeded(Exception):
    def __init__(self, scope: str, limit: int) -> None:
        super().__init__(f"{scope} token quota of {limit} reached")
        self.scope, self.limit = scope, limit


class QuotaManager:
    """Per-user daily / monthly token quotas (0 = unlimited), shared across workers."""

    def __init__(self, kv: KV, daily: int, monthly: int) -> None:
        self.kv, self.daily, self.monthly = kv, daily, monthly

    @staticmethod
    def _keys(user_id: int) -> tuple[str, str]:
        t = time.gmtime()
        return f"tok:d:{user_id}:{t.tm_year}{t.tm_yday:03d}", f"tok:m:{user_id}:{t.tm_year}{t.tm_mon:02d}"

    def used(self, user_id: int) -> dict[str, int]:
        d, m = self._keys(user_id)
        return {"daily": int(self.kv.get(d) or 0), "monthly": int(self.kv.get(m) or 0)}

    def check(self, user_id: int) -> None:
        u = self.used(user_id)
        if self.daily > 0 and u["daily"] >= self.daily:
            raise QuotaExceeded("daily", self.daily)
        if self.monthly > 0 and u["monthly"] >= self.monthly:
            raise QuotaExceeded("monthly", self.monthly)

    def record(self, user_id: int, tokens: int) -> None:
        if tokens <= 0:
            return
        d, m = self._keys(user_id)
        self.kv.incrby(d, tokens, 2 * 86400)
        self.kv.incrby(m, tokens, 35 * 86400)
