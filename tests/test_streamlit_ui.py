"""Headless Streamlit smoke tests (streamlit.testing.v1.AppTest). Run in CI where Streamlit is installed."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

APP = str(Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py")
HAVE = importlib.util.find_spec("streamlit") is not None


def fake_response(payload, status=200):
    r = MagicMock()
    r.status_code, r.ok = status, status < 400
    r.json.return_value = payload
    r.text = str(payload)
    return r


def make_fake_request(role):
    def fake(method, url, **kw):
        if url.endswith("/auth/me"):
            return fake_response({"id": 1, "username": "admin", "role": role})
        return fake_request(method, url, **kw)

    return fake


def fake_request(method, url, **kw):
    if url.endswith("/documents/shared/with-me"):
        return fake_response([])
    if url.endswith("/admin/usage"):
        return fake_response([])
    if url.endswith("/documents"):
        return fake_response([{
            "id": "d1", "filename": "policy.pdf", "file_type": "pdf", "size_bytes": 2048, "status": "ready",
            "progress": 1.0, "pages": 3, "chunks": 5, "error": "", "warnings": [], "created_at": "2026-01-01",
        }])
    if url.endswith("/admin/stats"):
        return fake_response({"users": 2, "documents_ready": 1, "chunks": 5, "messages": 0, "keyword_index": "FTS"})
    if url.endswith("/admin/users"):
        return fake_response([{"id": 1, "username": "admin", "role": "admin", "disabled": 0, "documents": 1, "created_at": "x"}])
    if url.endswith("/admin/audit"):
        return fake_response([{"id": 1, "ts": "t", "username": "admin", "action": "login", "detail": "", "ip": ""}])
    return fake_response({})


@unittest.skipUnless(HAVE, "streamlit not installed")
class StreamlitSmokeTests(unittest.TestCase):
    def test_login_screen(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("Enterprise RAG" in t.value for t in at.title))

    def _logged_in(self, role):
        from streamlit.testing.v1 import AppTest

        health = fake_response({"llm": "extractive (no LLM)", "embedder": "minilm", "reranker": "active", "models_ready": True})
        with patch("requests.request", side_effect=make_fake_request(role)), patch("requests.get", return_value=health):
            at = AppTest.from_file(APP, default_timeout=30)
            at.session_state["token"] = "t"
            at.session_state["username"] = "admin"
            at.session_state["role"] = role
            return at.run()

    @staticmethod
    def _texts(at):
        return " ".join([m.value for m in at.markdown] + [e.label for e in at.expander])

    def test_user_view_has_no_admin_panel_or_activity(self):
        at = self._logged_in("user")
        self.assertFalse(at.exception, at.exception)
        self.assertNotIn("Recent activity", self._texts(at))
        self.assertNotIn("Admin", self._texts(at))

    def test_admin_view_shows_activity(self):
        at = self._logged_in("admin")
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Recent activity", self._texts(at))

    def test_session_cached_admin_role_is_not_trusted(self):
        """Even if session_state says admin, a server that reports 'user' hides the admin UI."""
        from streamlit.testing.v1 import AppTest

        health = fake_response({"llm": "x", "embedder": "minilm", "reranker": "active", "models_ready": True})
        with patch("requests.request", side_effect=make_fake_request("user")), patch("requests.get", return_value=health):
            at = AppTest.from_file(APP, default_timeout=30)
            at.session_state["token"], at.session_state["username"], at.session_state["role"] = "t", "u", "admin"
            at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertNotIn("Recent activity", self._texts(at))


if __name__ == "__main__":
    unittest.main()
