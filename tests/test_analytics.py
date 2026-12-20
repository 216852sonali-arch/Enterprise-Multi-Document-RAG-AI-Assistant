import csv
import tempfile
import unittest
from pathlib import Path

from enterprise_rag.analytics import answer_from_tables
from enterprise_rag.ingestion.pipeline import sha256_of_file

from helpers import make_services, wait_ready


class AnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = make_services()
        cls.u = cls.svc.db.create_user("an", "x")
        tmp = Path(tempfile.mkdtemp())
        p = tmp / "orders.csv"
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["order_id", "region", "product", "revenue", "units"])
            data = [
                (1, "North", "Widget", "1,000.50", 10), (2, "North", "Gadget", "500", 5),
                (3, "South", "Widget", "$250", 2), (4, "South", "Gadget", "750", 7),
                (5, "East", "Widget", "300", 3), (6, "East", "Widget", "", 1),
            ]
            w.writerows(data)
        doc, _ = cls.svc.ingestion.submit(cls.u, p, "orders.csv", sha256_of_file(p), p.stat().st_size)
        cls.doc = wait_ready(cls.svc, cls.u, doc["id"])

    @classmethod
    def tearDownClass(cls):
        cls.svc.close()

    def ask(self, q):
        return answer_from_tables(q, self.svc.tables, self.u)

    def test_sum(self):
        r = self.ask("What is the total revenue?")
        self.assertIn("2,800.5", r.text)

    def test_group_by(self):
        r = self.ask("total revenue by region")
        self.assertIn("North: 1,500.5", r.text)
        self.assertIn("South: 1,000", r.text)

    def test_average_with_filter(self):
        r = self.ask("What is the average revenue for North?")
        self.assertIn("750.25", r.text)
        self.assertIn("region = North", r.text)

    def test_max_min_count(self):
        self.assertIn("1,000.5", self.ask("What is the maximum revenue?").text)
        self.assertIn("250", self.ask("What is the lowest revenue?").text)
        self.assertIn("6", self.ask("How many rows are there in the orders file?").text.split(":")[-1])

    def test_which_highest(self):
        r = self.ask("Which region has the highest revenue?")
        self.assertIn("North", r.text)

    def test_top_n(self):
        r = self.ask("top 2 product by units")
        self.assertIn("Widget: 16", r.text)

    def test_not_analytic(self):
        self.assertIsNone(self.ask("What is the remote work policy?"))
        self.assertIsNone(self.ask("total banana count"))

    def test_agent_uses_exact_result(self):
        r = self.svc.agent.chat(self.u, "What is the total revenue by region?", "an1")
        self.assertIn("North: 1,500.5", r["answer"])
        self.assertTrue(any("computed exactly" in t.lower() for t in r["trace"]))
        self.assertEqual(r["sources"][0]["section"], "computed result")


class AnalyticsLifecycleTests(unittest.TestCase):
    def test_isolation_and_delete(self):
        svc = make_services()
        try:
            u = svc.db.create_user("a", "x")
            other = svc.db.create_user("b", "x")
            p = Path(tempfile.mkdtemp()) / "t.csv"
            p.write_text("name,amount\nx,5\ny,7\n")
            doc, _ = svc.ingestion.submit(u, p, "t.csv", sha256_of_file(p), 20)
            wait_ready(svc, u, doc["id"])
            self.assertIn("12", answer_from_tables("total amount", svc.tables, u).text)
            self.assertIsNone(answer_from_tables("total amount", svc.tables, other))
            svc.ingestion.delete_document(u, doc["id"])
            self.assertIsNone(answer_from_tables("total amount", svc.tables, u))
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()


class FalsePositiveTests(unittest.TestCase):
    def test_prose_questions_not_hijacked(self):
        svc = make_services()
        try:
            u = svc.db.create_user("fp", "x")
            p = Path(tempfile.mkdtemp()) / "sales.csv"
            p.write_text("region,revenue\nNorth,10\nSouth,20\n")
            doc, _ = svc.ingestion.submit(u, p, "sales.csv", sha256_of_file(p), 30)
            wait_ready(svc, u, doc["id"])
            for q in ["How many days per week can employees work remotely?",
                      "How many people attended the meeting?",
                      "What is the most important policy?"]:
                self.assertIsNone(answer_from_tables(q, svc.tables, u), q)
            self.assertIn("2", answer_from_tables("how many rows in sales.csv", svc.tables, u).text)
        finally:
            svc.close()
