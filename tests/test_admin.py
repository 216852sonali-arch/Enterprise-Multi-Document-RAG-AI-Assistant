import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from enterprise_rag.api import main as api

from helpers import make_services, wait_ready, write_sample_files

REQ = SimpleNamespace(client=SimpleNamespace(host="5.5.5.5"))


class AdminTests(unittest.TestCase):
    def setUp(self):
        self.svc = make_services()

    def tearDown(self):
        self.svc.close()

    def reg(self, name, pw="password123"):
        return api.register(REQ, SimpleNamespace(username=name, password=pw), self.svc)

    def test_first_user_is_admin_others_are_not(self):
        self.assertEqual(self.reg("boss").role, "admin")
        self.assertEqual(self.reg("emp").role, "user")

    def test_admin_username_env_bootstrap(self):
        svc = make_services(admin_username="Root")
        try:
            api.register(REQ, SimpleNamespace(username="first", password="password123"), svc)
            self.assertEqual(api.register(REQ, SimpleNamespace(username="root", password="password123"), svc).role, "admin")
        finally:
            svc.close()

    def test_registration_closed_after_first_user(self):
        svc = make_services(allow_registration=False)
        try:
            api.register(REQ, SimpleNamespace(username="owner", password="password123"), svc)  # bootstrap allowed
            with self.assertRaises(api.HTTPException) as e:
                api.register(REQ, SimpleNamespace(username="other", password="password123"), svc)
            self.assertEqual(e.exception.status_code, 403)
        finally:
            svc.close()

    def test_non_admin_forbidden(self):
        self.reg("boss"); self.reg("emp")
        emp = api.CurrentUser(2, "emp", "user")
        with self.assertRaises(api.HTTPException) as e:
            api.require_admin(emp)
        self.assertEqual(e.exception.status_code, 403)

    def test_disable_blocks_login_and_tokens_then_enable(self):
        self.reg("boss"); self.reg("emp")
        admin = api.CurrentUser(1, "boss", "admin")
        tok = api.login(REQ, SimpleNamespace(username="emp", password="password123"), self.svc).access_token
        api.admin_disable_user(REQ, 2, admin, self.svc)
        with self.assertRaises(api.HTTPException) as e:
            api.get_current_user(tok, self.svc)
        self.assertEqual(e.exception.status_code, 401)
        with self.assertRaises(api.HTTPException) as e:
            api.login(REQ, SimpleNamespace(username="emp", password="password123"), self.svc)
        self.assertEqual(e.exception.status_code, 403)
        api.admin_enable_user(REQ, 2, admin, self.svc)
        self.assertEqual(api.get_current_user(tok, self.svc).username, "emp")

    def test_cannot_disable_or_delete_self(self):
        self.reg("boss")
        admin = api.CurrentUser(1, "boss", "admin")
        for fn in (api.admin_disable_user, api.admin_delete_user):
            with self.assertRaises(api.HTTPException) as e:
                fn(REQ, 1, admin, self.svc)
            self.assertEqual(e.exception.status_code, 400)

    def test_delete_user_purges_everything(self):
        self.reg("boss"); self.reg("emp")
        admin = api.CurrentUser(1, "boss", "admin")
        emp = api.CurrentUser(2, "emp", "user")
        files = write_sample_files(Path(tempfile.mkdtemp()))
        res = api.upload_documents(
            REQ, [SimpleNamespace(filename="policy.pdf", file=io.BytesIO(files["pdf"].read_bytes())),
                  SimpleNamespace(filename="sales.csv", file=io.BytesIO(files["csv"].read_bytes()))],
            emp, self.svc).results
        for r in res:
            wait_ready(self.svc, 2, r.document.id)
        api.chat(REQ, SimpleNamespace(question="remote work days", session_id="s", doc_ids=None, filters=None), emp, self.svc)
        self.assertGreater(self.svc.store.count(), 0)
        self.assertTrue(self.svc.tables.list_tables(2))
        api.admin_delete_user(REQ, 2, admin, self.svc)
        self.assertIsNone(self.svc.db.get_user(2))
        self.assertEqual(self.svc.store.count(), 0)
        self.assertEqual(self.svc.tables.list_tables(2), [])
        self.assertEqual(self.svc.indexes.search(2, "remote work", 5), [])
        self.assertEqual(self.svc.db.get_messages(2, "s"), [])
        self.assertEqual(self.svc.db.list_documents(2), [])

    def test_audit_trail_and_stats(self):
        self.reg("boss")
        admin = api.CurrentUser(1, "boss", "admin")
        api.login(REQ, SimpleNamespace(username="boss", password="password123"), self.svc)
        with self.assertRaises(api.HTTPException):
            api.login(REQ, SimpleNamespace(username="boss", password="bad-password"), self.svc)
        actions = [a["action"] for a in api.admin_audit(100, 0, admin, self.svc)]
        for needed in ("register", "login", "login_failed"):
            self.assertIn(needed, actions)
        self.assertEqual(api.admin_stats(admin, self.svc)["users"], 1)
        self.assertEqual([u["username"] for u in api.admin_list_users(admin, self.svc)], ["boss"])


class MigrationTests(unittest.TestCase):
    def test_old_database_gets_new_columns(self):
        import sqlite3

        from enterprise_rag.db import Database

        path = Path(tempfile.mkdtemp()) / "old.db"
        c = sqlite3.connect(path)
        c.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE COLLATE NOCASE,"
                  " password_hash TEXT NOT NULL, created_at TEXT NOT NULL)")
        c.execute("INSERT INTO users(username,password_hash,created_at) VALUES('legacy','h','2026-01-01')")
        c.commit(); c.close()
        db = Database(path)
        u = db.get_user_by_name("legacy")
        self.assertEqual(u["role"], "user")
        self.assertEqual(u["disabled"], 0)


if __name__ == "__main__":
    unittest.main()


class PasswordAndDuplicateTests(unittest.TestCase):
    def test_change_password_revokes_old_tokens(self):
        svc = make_services()
        try:
            api.register(REQ, SimpleNamespace(username="pw", password="password123"), svc)
            tok = api.login(REQ, SimpleNamespace(username="pw", password="password123"), svc).access_token
            user = api.get_current_user(tok, svc)
            with self.assertRaises(api.HTTPException) as e:
                api.change_password(REQ, SimpleNamespace(old_password="wrong", new_password="newpassword1"), user, svc)
            self.assertEqual(e.exception.status_code, 400)
            api.change_password(REQ, SimpleNamespace(old_password="password123", new_password="newpassword1"), user, svc)
            with self.assertRaises(api.HTTPException) as e:
                api.get_current_user(tok, svc)  # old token is dead
            self.assertEqual(e.exception.status_code, 401)
            with self.assertRaises(api.HTTPException):
                api.login(REQ, SimpleNamespace(username="pw", password="password123"), svc)
            tok2 = api.login(REQ, SimpleNamespace(username="pw", password="newpassword1"), svc).access_token
            self.assertEqual(api.get_current_user(tok2, svc).username, "pw")
        finally:
            svc.close()

    def test_db_blocks_duplicate_active_documents(self):
        from enterprise_rag.db import Database, DuplicateDocumentError

        db = Database(Path(tempfile.mkdtemp()) / "d.db")
        u = db.create_user("x", "h")
        first = db.create_document(u, "a.pdf", "pdf", "HASH", 1)
        with self.assertRaises(DuplicateDocumentError):
            db.create_document(u, "a-copy.pdf", "pdf", "HASH", 1)
        db.update_document(first, status="failed")  # failed uploads may be retried
        self.assertTrue(db.create_document(u, "a.pdf", "pdf", "HASH", 1))
        other = db.create_user("y", "h")
        self.assertTrue(db.create_document(other, "a.pdf", "pdf", "HASH", 1))  # per-user, not global
