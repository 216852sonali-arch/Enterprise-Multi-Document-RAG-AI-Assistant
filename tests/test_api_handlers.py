"""Calls the route functions directly. When the real FastAPI is installed the
live-HTTP tests in test_api_http.py run as well."""
import io
import json
import tempfile
import unittest
from types import SimpleNamespace

from helpers import make_services, wait_ready, write_sample_files
from pathlib import Path

from enterprise_rag.api import main as api


REQ = SimpleNamespace(client=SimpleNamespace(host="9.9.9.9"))


class Upload:
    def __init__(self, name, data):
        self.filename, self.file = name, io.BytesIO(data)


class HandlerTests(unittest.TestCase):
    def setUp(self):
        self.svc = make_services()
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        self.svc.close()

    def test_register_login_me(self):
        u = api.register(REQ, SimpleNamespace(username="carol", password="password123"), self.svc)
        self.assertEqual(u.username, "carol")
        with self.assertRaises(api.HTTPException) as e:
            api.register(REQ, SimpleNamespace(username="carol", password="password123"), self.svc)
        self.assertEqual(e.exception.status_code, 409)
        req = SimpleNamespace(client=SimpleNamespace(host="1.2.3.4"))
        tok = api.login(req, SimpleNamespace(username="carol", password="password123"), self.svc)
        user = api.get_current_user(tok.access_token, self.svc)
        self.assertEqual(user.username, "carol")
        for _ in range(5):
            with self.assertRaises(api.HTTPException):
                api.login(req, SimpleNamespace(username="carol", password="nope"), self.svc)
        with self.assertRaises(api.HTTPException) as e:
            api.login(req, SimpleNamespace(username="carol", password="password123"), self.svc)
        self.assertEqual(e.exception.status_code, 429)
        with self.assertRaises(api.HTTPException) as e:
            api.get_current_user("garbage", self.svc)
        self.assertEqual(e.exception.status_code, 401)

    def test_upload_chat_delete(self):
        self.svc.db.create_user("dave", "x")
        user = api.CurrentUser(1, "dave")
        files = write_sample_files(self.tmp)
        ups = [
            Upload("../../etc/policy.pdf", files["pdf"].read_bytes()),
            Upload("evil.exe", b"MZ"),
            Upload("empty.txt", b""),
            Upload("sales.csv", files["csv"].read_bytes()),
        ]
        res = api.upload_documents(REQ, ups, user, self.svc).results
        self.assertEqual([r.outcome for r in res], ["accepted", "rejected", "rejected", "accepted"])
        self.assertEqual(res[0].filename, "policy.pdf")
        for r in res:
            if r.document:
                wait_ready(self.svc, 1, r.document.id)
        dup = api.upload_documents(REQ, [Upload("again.pdf", files["pdf"].read_bytes())], user, self.svc).results[0]
        self.assertEqual(dup.outcome, "duplicate")
        docs = api.list_documents(user, self.svc)
        self.assertEqual(len(docs), 2)
        out = api.chat(REQ, SimpleNamespace(question="How many days per week remote work?", session_id=None, doc_ids=None, filters=None), user, self.svc)
        self.assertIn("three days", out["answer"])
        # streaming endpoint
        resp = api.chat_stream(REQ, SimpleNamespace(question="expense meals per day", session_id="abc", doc_ids=None, filters=None), user, self.svc)
        lines = [json.loads(b) for b in resp.body_iterator]
        self.assertEqual(lines[0]["event"], "meta")
        self.assertEqual(lines[-1]["session_id"], "abc")
        # bad doc filter
        with self.assertRaises(api.HTTPException):
            api.chat(REQ, SimpleNamespace(question="x", session_id=None, doc_ids=["nope"], filters=None), user, self.svc)
        self.assertEqual(len(api.list_sessions(user, self.svc)), 2)
        api.delete_document(REQ, docs[0]["id"], user, self.svc)
        with self.assertRaises(api.HTTPException):
            api.delete_document(REQ, docs[0]["id"], user, self.svc)

    def test_size_limit(self):
        svc = make_services(max_upload_mb=1)
        try:
            svc.db.create_user("e", "x")
            r = api.upload_documents(REQ, [Upload("big.txt", b"a" * (2 * 1024 * 1024))], api.CurrentUser(1, "e"), svc).results[0]
            self.assertEqual(r.outcome, "rejected")
            self.assertIn("limit", r.error)
            self.assertEqual(list(svc.settings.upload_path.iterdir()), [])
        finally:
            svc.close()


if __name__ == "__main__":
    unittest.main()
