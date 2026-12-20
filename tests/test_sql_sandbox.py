import tempfile
import time
import unittest
from pathlib import Path

from enterprise_rag.analytics import answer_with_generated_sql
from enterprise_rag.ingestion.pipeline import sha256_of_file
from enterprise_rag.ingestion.tables import SQLRejected

from helpers import make_services, wait_ready


class FakeSQLLLM:
    name = "fake"

    def __init__(self, sql):
        self.sql = sql

    def generate(self, messages, max_tokens=None):
        return self.sql


def upload(svc, uid, name, text):
    p = Path(tempfile.mkdtemp()) / name
    p.write_text(text)
    doc, _ = svc.ingestion.submit(uid, p, name, sha256_of_file(p), len(text))
    wait_ready(svc, uid, doc["id"])
    return svc.tables.list_tables(uid)


class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = make_services()
        cls.a = cls.svc.db.create_user("a", "x")
        cls.b = cls.svc.db.create_user("b", "x")
        cls.ta = upload(cls.svc, cls.a, "orders.csv", "region,revenue,cost\nN,100,60\nN,200,150\nS,50,10\n")
        cls.tb = upload(cls.svc, cls.b, "secret.csv", "ssn,name\n111,eve\n")
        cls.t = cls.ta[0].table
        cls.allowed = {cls.t}

    @classmethod
    def tearDownClass(cls):
        cls.svc.close()

    def run_sql(self, sql, allowed=None):
        return self.svc.tables.run_sandboxed(sql, allowed or self.allowed)

    def test_valid_select_and_cte(self):
        cols, rows = self.run_sql(f"SELECT c0, SUM(CAST(c1 AS REAL)) - SUM(CAST(c2 AS REAL)) AS profit FROM {self.t} GROUP BY c0 ORDER BY c0")
        self.assertEqual(rows, [("N", 90.0), ("S", 40.0)])
        cols, rows = self.run_sql(f"WITH x AS (SELECT c0, c1 FROM {self.t}) SELECT COUNT(*) FROM x")
        self.assertEqual(rows, [(3,)])

    def test_rejects_dangerous_statements(self):
        for sql in [
            f"DROP TABLE {self.t}", f"DELETE FROM {self.t}", f"UPDATE {self.t} SET c0='x'",
            f"INSERT INTO {self.t} VALUES ('a','b','c')", "ATTACH DATABASE '/tmp/x.db' AS x",
            "PRAGMA table_info(tables_meta)", f"SELECT 1; DROP TABLE {self.t}",
            "CREATE TABLE z(a)", "SELECT load_extension('x')", "VACUUM",
        ]:
            with self.assertRaises(SQLRejected, msg=sql):
                self.run_sql(sql)
        self.assertEqual(self.run_sql(f"SELECT COUNT(*) FROM {self.t}")[1], [(3,)])  # still intact

    def test_cannot_read_other_tenants_or_metadata(self):
        other = self.tb[0].table
        for sql in [
            f"SELECT * FROM {other}",
            f"SELECT * FROM {self.t} UNION SELECT * FROM {other}",
            "SELECT * FROM tables_meta",
            "SELECT * FROM sqlite_master",
            f"SELECT (SELECT c0 FROM {other} LIMIT 1)",
        ]:
            with self.assertRaises(SQLRejected, msg=sql):
                self.run_sql(sql)

    def test_recursion_and_runaway_queries_are_stopped(self):
        with self.assertRaises(SQLRejected):
            self.run_sql("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r) SELECT n FROM r")
        t0 = time.time()
        with self.assertRaises(SQLRejected):
            joins = ", ".join(f"{self.t} t{i}" for i in range(22))  # 3**22 rows: would run for hours
            self.svc.tables.run_sandboxed(f"SELECT COUNT(*) FROM {joins}", self.allowed, timeout_s=1.0)
        self.assertLess(time.time() - t0, 10)

    def test_row_cap(self):
        cols, rows = self.svc.tables.run_sandboxed(f"SELECT * FROM {self.t}", self.allowed, max_rows=2)
        self.assertEqual(len(rows), 2)

    def test_llm_sql_end_to_end_and_failures(self):
        good = FakeSQLLLM(f"```sql\nSELECT c0 AS region, SUM(CAST(c1 AS REAL)) / SUM(CAST(c2 AS REAL)) AS margin FROM {self.t} GROUP BY c0;\n```")
        r = answer_with_generated_sql("What is the revenue to cost ratio per region in orders?", self.svc.tables, self.a, good)
        self.assertIn("generated SQL", r.text)
        self.assertIn("region | margin", r.text)
        evil = FakeSQLLLM(f"SELECT * FROM {self.tb[0].table}")
        self.assertIsNone(answer_with_generated_sql("total revenue per region in orders", self.svc.tables, self.a, evil))
        junk = FakeSQLLLM("I cannot do that")
        self.assertIsNone(answer_with_generated_sql("total revenue per region in orders", self.svc.tables, self.a, junk))
        self.assertIsNone(answer_with_generated_sql("total revenue per region in orders", self.svc.tables, self.a, None))
        self.assertIsNone(answer_with_generated_sql("what is the remote work policy per team", self.svc.tables, self.a, good))

    def test_agent_uses_generated_sql_when_llm_present(self):
        llm = FakeSQLLLM(f"SELECT SUM(CAST(c1 AS REAL)) - SUM(CAST(c2 AS REAL)) FROM {self.t}")
        llm.stream = lambda m, n=None: iter(["Profit is 130 [1]."])
        orig = self.svc.llm.current
        self.svc.llm.current = lambda: llm
        try:
            r = self.svc.agent.chat(self.a, "What is the difference between total revenue and total cost in orders?", "sq1")
        finally:
            self.svc.llm.current = orig
        self.assertTrue(any("generated" in t.lower() or "calculation" in t.lower() for t in r["trace"]))


if __name__ == "__main__":
    unittest.main()
