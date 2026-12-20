import unittest

from enterprise_rag.infra.kv import (
    AnswerCache, MemoryKV, QuotaExceeded, QuotaManager, RateLimiter, RedisKV, cache_key,
)

from helpers import FakeRedis, make_services, make_settings


class KVContract:
    def kv(self):
        raise NotImplementedError

    def test_basic_ops(self):
        kv = self.kv()
        kv.set("a", "1")
        self.assertEqual(kv.get("a"), "1")
        self.assertEqual(kv.incrby("n", 2, 60), 2)
        self.assertEqual(kv.incrby("n", 3, 60), 5)
        kv.sadd("s", "x"); kv.sadd("s", "y")
        self.assertEqual(kv.smembers("s"), {"x", "y"})
        kv.delete("a", "n")
        self.assertIsNone(kv.get("a"))
        self.assertTrue(kv.ping())

    def test_rate_limiter_is_shared_by_key(self):
        rl = RateLimiter(self.kv(), 3, 60)
        self.assertEqual([rl.allow("u1") for _ in range(5)], [True, True, True, False, False])
        self.assertTrue(rl.allow("u2"))

    def test_cache_invalidation_by_document_and_user(self):
        cache = AnswerCache(self.kv(), 3600)
        cache.put("k1", {"answer": "a"}, 1, ["docA", "docB"])
        cache.put("k2", {"answer": "b"}, 1, ["docB"])
        cache.put("k3", {"answer": "c"}, 2, ["docC"])
        self.assertEqual(cache.invalidate_doc("docA"), 1)
        self.assertIsNone(cache.get("k1"))
        self.assertEqual(cache.get("k2")["answer"], "b")
        self.assertEqual(cache.invalidate_user(1), 2)  # k1 already gone, k2 + stale index entry
        self.assertIsNone(cache.get("k2"))
        self.assertEqual(cache.get("k3")["answer"], "c")

    def test_quota(self):
        q = QuotaManager(self.kv(), daily=100, monthly=0)
        q.check(7)
        q.record(7, 60); q.check(7)
        q.record(7, 60)
        with self.assertRaises(QuotaExceeded) as e:
            q.check(7)
        self.assertEqual(e.exception.scope, "daily")
        q.check(8)  # other users unaffected
        QuotaManager(self.kv(), 0, 0).check(7)  # 0 = unlimited


class MemoryKVTests(KVContract, unittest.TestCase):
    def kv(self):
        return MemoryKV()

    def test_ttl_expiry(self):
        kv = MemoryKV()
        kv.set("x", "1", ttl=1)
        kv._d["x"] = (0.0, "1")  # already expired
        self.assertIsNone(kv.get("x"))


class RedisKVTests(KVContract, unittest.TestCase):
    def kv(self):
        return RedisKV("redis://unused", client=FakeRedis())

    def test_first_incr_sets_expiry(self):
        r = FakeRedis()
        kv = RedisKV("x", client=r)
        kv.incrby("c", 1, 61)
        self.assertEqual(r.ttl["c"], 61)


class CacheKeyTests(unittest.TestCase):
    def test_every_input_changes_the_key(self):
        base = cache_key("What is X?", ["d1", "d2"], {1: 3}, -5.0)
        self.assertEqual(base, cache_key("  what is x? ", ["d2", "d1"], {1: 3}, -5.0))  # normalised
        self.assertNotEqual(base, cache_key("What is X?", ["d1"], {1: 3}, -5.0))        # allowed docs
        self.assertNotEqual(base, cache_key("What is X?", ["d1", "d2"], {1: 4}, -5.0))  # collection version
        self.assertNotEqual(base, cache_key("What is X?", ["d1", "d2"], {1: 3}, -4.0))  # rerank threshold


class MultiWorkerGuardTests(unittest.TestCase):
    def test_refuses_unsafe_multi_worker_configs(self):
        from enterprise_rag.services import Services

        with self.assertRaises(RuntimeError) as e:
            Services(make_settings(api_workers=4, vector_backend="memory"))
        self.assertIn("REDIS_URL", str(e.exception))
        self.assertIn("chroma_http", str(e.exception))
        with self.assertRaises(RuntimeError):
            Services(make_settings(ingest_mode="queue"))

    def test_single_worker_defaults_work(self):
        svc = make_services()
        try:
            self.assertEqual(svc.kv.kind, "memory")
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
