"""Real HTTP tests (FastAPI TestClient). Skipped automatically if FastAPI is absent."""
import json
import tempfile
import time
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient
    HAVE = True
except Exception:  # pragma: no cover
    HAVE = False

from helpers import make_settings, write_sample_files


@unittest.skipUnless(HAVE, "fastapi/httpx not installed")
class HttpTests(unittest.TestCase):
    def test_full_flow(self):
        from enterprise_rag.api.main import create_app

        files = write_sample_files(Path(tempfile.mkdtemp()))
        with TestClient(create_app(make_settings())) as c:
            self.assertEqual(c.get("/health").json()["status"], "ok")
            self.assertEqual(c.get("/documents").status_code, 401)
            r = c.post("/auth/register", json={"username": "erin", "password": "password123"})
            self.assertEqual(r.status_code, 201)
            bad = c.post("/auth/token", data={"username": "erin", "password": "wrongwrong"})
            self.assertEqual(bad.status_code, 401)
            tok = c.post("/auth/token", data={"username": "erin", "password": "password123"}).json()["access_token"]
            h = {"Authorization": f"Bearer {tok}"}
            with open(files["pdf"], "rb") as fh:
                up = c.post("/documents", files=[("files", ("policy.pdf", fh, "application/pdf"))], headers=h)
            self.assertEqual(up.status_code, 202)
            self.assertEqual(up.json()["results"][0]["outcome"], "accepted")
            for _ in range(100):
                docs = c.get("/documents", headers=h).json()
                if docs[0]["status"] in ("ready", "failed"):
                    break
                time.sleep(0.1)
            self.assertEqual(docs[0]["status"], "ready")
            ans = c.post("/chat", json={"question": "How many days remote work per week?"}, headers=h).json()
            self.assertIn("three days", ans["answer"])
            with c.stream("POST", "/chat/stream", json={"question": "expense meals", "session_id": "s1"}, headers=h) as s:
                events = [json.loads(line) for line in s.iter_lines() if line]
            self.assertEqual(events[0]["event"], "meta")
            self.assertEqual(events[-1]["event"], "done")
            hist = c.get("/chat/sessions/s1", headers=h).json()
            self.assertEqual(len(hist), 2)
            self.assertEqual(c.delete(f"/documents/{docs[0]['id']}", headers=h).status_code, 204)

            # ---- roles: erin registered first => admin; frank is a normal user
            self.assertEqual(c.get("/auth/me", headers=h).json()["role"], "admin")
            c.post("/auth/register", json={"username": "frank", "password": "password123"})
            ftok = c.post("/auth/token", data={"username": "frank", "password": "password123"}).json()["access_token"]
            fh = {"Authorization": f"Bearer {ftok}"}
            self.assertEqual(c.get("/admin/users", headers=fh).status_code, 403)
            users = c.get("/admin/users", headers=h)
            self.assertEqual(users.status_code, 200)
            self.assertEqual({u["username"] for u in users.json()}, {"erin", "frank"})
            audit = c.get("/admin/audit", headers=h).json()
            self.assertTrue({"register", "login", "upload", "chat"} <= {a["action"] for a in audit})
            fid = next(u["id"] for u in users.json() if u["username"] == "frank")
            self.assertEqual(c.post(f"/admin/users/{fid}/disable", headers=h).status_code, 204)
            self.assertEqual(c.get("/auth/me", headers=fh).status_code, 401)
            self.assertEqual(c.delete(f"/admin/users/{fid}", headers=h).status_code, 204)

            # ---- new endpoints: job status, usage, llm test, readiness
            with open(files["csv"], "rb") as fh:
                up2 = c.post("/documents", files=[("files", ("sales.csv", fh, "text/csv"))], headers=h)
            did = up2.json()["results"][0]["document"]["id"]
            job = c.get(f"/documents/{did}/job", headers=h).json()
            self.assertEqual(job["doc_id"], did)
            self.assertEqual(c.post(f"/documents/{did}/retry", headers=h).status_code, 409)  # not failed
            self.assertIn("tokens_today", c.get("/chat/usage", headers=h).json())
            self.assertIn("ok", c.get("/admin/llm-test", headers=h).json())
            self.assertIn("components", c.get("/ready").json())
            self.assertEqual(c.get("/chat/usage").status_code, 401)

            # ---- ops endpoints / headers
            r = c.get("/health")
            self.assertIn("X-Request-ID", r.headers)
            self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff")
            self.assertIn(c.get("/ready").status_code, (200, 503))


if __name__ == "__main__":
    unittest.main()
