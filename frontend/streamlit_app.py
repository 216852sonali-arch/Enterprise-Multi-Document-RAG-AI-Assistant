"""Streamlit front-end for the Enterprise RAG Assistant."""

import json
import os
import uuid
from typing import Any

import requests
import streamlit as st

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
ALLOWED_TYPES = ["pdf", "docx", "csv", "tsv", "xlsx", "xlsm", "txt", "md", "markdown", "log"]

st.set_page_config(page_title="Enterprise RAG Assistant", page_icon="📚", layout="wide")


# ----------------------------------------------------------------- state / http
def _init_state() -> None:
    defaults: dict[str, Any] = {
        "token": None, "username": None, "session_id": uuid.uuid4().hex, "messages": [],
        "uploader_key": 0, "docs": [], "had_pending": False, "role": "user",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {st.session_state.token}"} if st.session_state.token else {}


def _logout(message: str | None = None) -> None:
    for k in ("token", "username", "messages", "docs"):
        st.session_state[k] = None if k in ("token", "username") else []
    st.session_state["role"] = "user"
    st.session_state.session_id = uuid.uuid4().hex
    if message:
        st.session_state["flash"] = message


def _detail(resp: requests.Response) -> str:
    try:
        d = resp.json().get("detail", resp.text)
        return d if isinstance(d, str) else json.dumps(d)
    except ValueError:
        return resp.text[:300] or f"HTTP {resp.status_code}"


def api(method: str, path: str, **kw: Any) -> requests.Response | None:
    """Call the API; returns None (after showing an error) on connection failure."""
    kw.setdefault("timeout", 60)
    try:
        resp = requests.request(method, f"{API_URL}{path}", headers=_headers(), **kw)
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Start it with `uvicorn enterprise_rag.api.main:app`.")
        return None
    except requests.exceptions.Timeout:
        st.error("The request timed out.")
        return None
    if resp.status_code == 401 and st.session_state.token:
        _logout("Your session expired - please sign in again.")
        st.rerun()
    return resp


# ------------------------------------------------------------------------ auth
def login_screen() -> None:
    st.title("📚 Enterprise RAG Assistant")
    st.caption("Hybrid BM25 + vector search · cross-encoder re-ranking · LangGraph reasoning · 100% free & local")
    if st.session_state.get("flash"):
        st.warning(st.session_state.pop("flash"))
    tab_in, tab_up = st.tabs(["Sign in", "Create account"])
    with tab_in:
        with st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Sign in", type="primary"):
                r = api("POST", "/auth/token", data={"username": u, "password": p})
                if r is not None and r.ok:
                    st.session_state.token = r.json()["access_token"]
                    st.session_state.username = u
                    me = api("GET", "/auth/me")
                    st.session_state.role = me.json().get("role", "user") if me is not None and me.ok else "user"
                    st.rerun()
                elif r is not None:
                    st.error(_detail(r))
    with tab_up:
        with st.form("register"):
            u = st.text_input("Choose a username (3-64 chars: letters, digits, . _ - @)")
            p = st.text_input("Choose a password (min 8 characters)", type="password")
            if st.form_submit_button("Create account"):
                r = api("POST", "/auth/register", json={"username": u, "password": p})
                if r is not None and r.status_code == 201:
                    st.success("Account created - you can sign in now.")
                elif r is not None:
                    st.error(_detail(r))


# ------------------------------------------------------------------- documents
def _fmt_size(n: int) -> str:
    return f"{n / 1_048_576:.1f} MB" if n >= 1_048_576 else f"{max(n // 1024, 1)} KB"


def _fetch_docs() -> list[dict[str, Any]]:
    r = api("GET", "/documents")
    return r.json() if r is not None and r.ok else st.session_state.docs


def _docs_panel() -> None:
    docs = _fetch_docs()
    st.session_state.docs = docs
    pending = any(d["status"] in ("queued", "processing") for d in docs)
    if not docs:
        st.caption("No documents yet.")
    for d in docs:
        icon = {"ready": "✅", "failed": "❌", "processing": "⏳", "queued": "🕒"}.get(d["status"], "•")
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"{icon} **{d['filename']}**  \n{_fmt_size(d['size_bytes'])} · {d['status']}")
            if c2.button("🗑", key=f"del_{d['id']}", help="Delete this document"):
                api("DELETE", f"/documents/{d['id']}")
                st.rerun()
            if d["status"] in ("queued", "processing"):
                st.progress(min(float(d["progress"]), 1.0), text=f"{int(d['progress'] * 100)}% · {d['chunks']} chunks")
            elif d["status"] == "ready":
                pages = f"{d['pages']} pages · " if d["pages"] else ""
                st.caption(f"{pages}{d['chunks']} chunks indexed")
            if d["error"]:
                st.error(d["error"])
            if d["status"] == "failed" and st.button("↻ Retry indexing", key=f"retry_{d['id']}"):
                r = api("POST", f"/documents/{d['id']}/retry")
                if r is not None and not r.ok:
                    st.error(_detail(r))
                st.rerun()
            if d["status"] == "ready":
                with st.expander("Share"):
                    who = st.text_input("Username to share with", key=f"share_user_{d['id']}")
                    if st.button("Grant read access", key=f"share_{d['id']}") and who:
                        r = api("POST", f"/documents/{d['id']}/share", json={"username": who})
                        st.success("Shared.") if r is not None and r.ok else st.error(_detail(r) if r is not None else "Failed")
            for w in d.get("warnings", []):
                st.warning(w)
    if st.session_state.had_pending and not pending:
        st.session_state.had_pending = False
        st.rerun()  # refresh the document scope selector
    st.session_state.had_pending = pending


def upload_section() -> None:
    files = st.file_uploader(
        "Upload documents (PDF, DOCX, CSV, XLSX, TXT, MD)",
        accept_multiple_files=True,
        type=ALLOWED_TYPES,
        key=f"uploader_{st.session_state.uploader_key}",
    )
    if st.button("Index files", type="primary", disabled=not files):
        bar = st.progress(0.0, text="Uploading…")
        total = len(files)
        for i, f in enumerate(files, start=1):
            bar.progress((i - 1) / total, text=f"Uploading {f.name} ({i}/{total})…")
            r = api("POST", "/documents", files=[("files", (f.name, f.getvalue()))], timeout=900)
            if r is None:
                break
            if not r.ok:
                st.error(f"{f.name}: {_detail(r)}")
                continue
            for res in r.json()["results"]:
                if res["outcome"] == "rejected":
                    st.error(f"{res['filename']}: {res['error']}")
                elif res["outcome"] == "duplicate":
                    st.info(f"{res['filename']} was already uploaded.")
        bar.empty()
        st.session_state.uploader_key += 1
        st.session_state.had_pending = True
        st.rerun()


# ------------------------------------------------------------------------ chat
def render_sources(sources: list[dict[str, Any]]) -> None:
    for s in sources:
        page, end = s.get("page", -1), s.get("page_end") or s.get("page", -1)
        loc = (f"pages {page}–{end}" if end and end > page else f"page {page}") if page > 0 else (s.get("section") or "")
        badges = " ".join(b for b in (
            "🖼 OCR" if s.get("ocr_used") else "", "▦ table" if s.get("element_type") == "table" else "",
            "◩ figure" if s.get("element_type") == "figure" else "") if b)
        st.markdown(f"**[{s['n']}] {s['filename']}** {('· ' + loc) if loc else ''} · relevance {s['score']} {badges}")
        st.caption(s["snippet"])


def render_extras(msg: dict[str, Any]) -> None:
    for w in msg.get("warnings", []):
        st.warning(w)
    if msg.get("llm_error") and st.session_state.get("role") == "admin":
        st.caption(f"Admin detail - AI model error: {msg['llm_error']}")
    if msg.get("sources"):
        with st.expander(f"📎 Sources ({len(msg['sources'])})"):
            render_sources(msg["sources"])
    if msg.get("trace"):
        with st.expander("🧠 How this answer was produced"):
            for t in msg["trace"]:
                st.markdown(f"- {t}")
            m = msg.get("metrics") or {}
            if m:
                st.caption(
                    f"Model: {msg.get('model', '?')} · total {m.get('latency_total_ms', 0):.0f} ms · "
                    f"retrieval {m.get('retrieve_ms', 0):.0f} ms · passages {int(m.get('n_context', 0))}"
                )


def stream_answer(question: str, doc_ids: list[str] | None) -> dict[str, Any] | None:
    holder: dict[str, Any] = {"meta": {}, "done": {}, "error": None, "replace": None}
    payload: dict[str, Any] = {"question": question, "session_id": st.session_state.session_id}
    if doc_ids:
        payload["doc_ids"] = doc_ids

    def gen():  # type: ignore[no-untyped-def]
        try:
            with requests.post(
                f"{API_URL}/chat/stream", json=payload, headers=_headers(), stream=True, timeout=(10, 300)
            ) as r:
                if r.status_code == 401:
                    holder["error"] = "unauthorized"
                    return
                if not r.ok:
                    holder["error"] = _detail(r)
                    return
                for line in r.iter_lines():
                    if not line:
                        continue
                    ev = json.loads(line)
                    kind = ev.get("event")
                    if kind == "meta":
                        holder["meta"] = ev
                    elif kind == "token":
                        yield ev["text"]
                    elif kind == "replace":
                        holder["replace"] = ev.get("text")
                    elif kind == "done":
                        holder["done"] = ev
                    elif kind == "error":
                        holder["error"] = ev.get("detail", "error")
        except requests.exceptions.RequestException as exc:
            holder["error"] = f"Connection problem: {exc}"

    placeholder = st.empty()
    placeholder.caption("🔎 Searching your documents…")
    box = st.empty()
    with box.container():
        text = st.write_stream(gen())
    placeholder.empty()
    if holder["replace"]:  # the verifier corrected / refused the streamed draft: show the verified answer only
        box.empty()
        box.markdown(holder["replace"])
    if holder["error"] == "unauthorized":
        _logout("Your session expired - please sign in again.")
        st.rerun()
    if holder["error"]:
        st.error(holder["error"])
        return None
    done, meta = holder["done"], holder["meta"]
    answer = done.get("answer") or holder["replace"] or (text if isinstance(text, str) else "")
    return {
        "role": "assistant", "content": answer, "sources": done.get("sources", []),
        "trace": meta.get("trace", []), "metrics": done.get("metrics", {}), "model": done.get("model", ""),
        "warnings": done.get("warnings", []), "llm_error": done.get("llm_error", ""),
    }


def chat_section() -> None:
    ready = [d for d in st.session_state.docs if d["status"] == "ready"]
    labels = {d["id"]: d["filename"] for d in ready}
    shared = api("GET", "/documents/shared/with-me")
    for d in (shared.json() if shared is not None and shared.ok else []):
        labels[d["id"]] = f"{d['filename']} (shared)"
        ready.append(d)
    selected = st.multiselect(
        "Search in (leave empty to search all documents)",
        options=list(labels), format_func=lambda i: labels[i], placeholder="All documents",
    )
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_extras(msg)

    if not ready and not any(d["status"] in ("queued", "processing") for d in st.session_state.docs):
        st.info("Upload one or more documents in the sidebar to get started.")
    question = st.chat_input("Ask a question about your documents…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            reply = stream_answer(question, selected or None)
            if reply:
                render_extras(reply)
        if reply:
            st.session_state.messages.append(reply)


def account_panel() -> None:
    with st.expander("🔑 Change password"):
        with st.form("chpw", clear_on_submit=True):
            old = st.text_input("Current password", type="password")
            new = st.text_input("New password (min 8 characters)", type="password")
            if st.form_submit_button("Change password"):
                r = api("POST", "/auth/change-password", json={"old_password": old, "new_password": new})
                if r is not None and r.status_code == 204:
                    _logout("Password changed - please sign in again.")
                    st.rerun()
                elif r is not None:
                    st.error(_detail(r))


# ----------------------------------------------------------------------- admin
def admin_panel() -> None:
    with st.expander("🛡 Admin"):
        stats = api("GET", "/admin/stats")
        if stats is None or not stats.ok:
            st.caption("Admin data unavailable.")
            return
        s = stats.json()
        st.caption(
            f"{s['users']} users · {s['documents_ready']} documents ready · {s['chunks']} chunks · "
            f"{s['messages']} messages · keyword index: {s.get('keyword_index', '?')}"
        )
        users = api("GET", "/admin/users")
        for u in (users.json() if users is not None and users.ok else []):
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.markdown(f"**{u['username']}** ({u['role']}) · {u['documents']} docs" + (" · 🚫 disabled" if u["disabled"] else ""))
            if u["username"] == st.session_state.username:
                continue
            if c3.button("Demote" if u["role"] == "admin" else "Make admin", key=f"role_{u['id']}"):
                api("POST", f"/admin/users/{u['id']}/role", json={"role": "user" if u["role"] == "admin" else "admin"})
                st.rerun()
            if c2.button("Enable" if u["disabled"] else "Disable", key=f"dis_{u['id']}"):
                api("POST", f"/admin/users/{u['id']}/{'enable' if u['disabled'] else 'disable'}")
                st.rerun()
            if c3.button("Delete", key=f"del_user_{u['id']}", help="Erase the account and ALL its data"):
                st.session_state[f"confirm_{u['id']}"] = True
            if st.session_state.get(f"confirm_{u['id']}"):
                st.warning(f"Permanently delete {u['username']} and all their documents?")
                if st.button("Yes, delete everything", key=f"yes_{u['id']}"):
                    api("DELETE", f"/admin/users/{u['id']}")
                    st.session_state.pop(f"confirm_{u['id']}", None)
                    st.rerun()
        if st.button("Test AI model connection", key="llm_test"):
            t = api("GET", "/admin/llm-test")
            if t is not None and t.ok:
                r = t.json()
                (st.success if r.get("ok") else st.error)(
                    f"{r.get('provider')}: " + (f"OK in {r.get('latency_ms')} ms" if r.get("ok") else str(r.get("error"))))
        usage = api("GET", "/admin/usage")
        if usage is not None and usage.ok and usage.json():
            st.markdown("**Token usage / estimated cost (30 days)**")
            st.dataframe(usage.json(), hide_index=True)
        audit = api("GET", "/admin/audit", params={"limit": 50})
        if audit is not None and audit.ok:  # server returns 403 to non-admins; the UI never even asks them
            st.markdown("**Recent activity**")
            st.dataframe(audit.json(), hide_index=True)


# ------------------------------------------------------------------------ main
def _health() -> dict[str, Any]:
    try:
        return requests.get(f"{API_URL}/health", timeout=5).json()  # type: ignore[no-any-return]
    except (requests.exceptions.RequestException, ValueError):
        return {}


def sidebar() -> None:
    with st.sidebar:
        st.markdown(f"👤 **{st.session_state.username}**")
        c1, c2 = st.columns(2)
        if c1.button("New chat"):
            st.session_state.messages = []
            st.session_state.session_id = uuid.uuid4().hex
            st.rerun()
        if c2.button("Sign out"):
            _logout()
            st.rerun()
        h = _health()
        st.caption(
            f"Answering with: **{h.get('llm', '?')}** · embeddings: {h.get('embedder', '?')} · "
            f"re-ranker: {h.get('reranker', '?')}"
        )
        if str(h.get("llm", "")).startswith("extractive"):
            st.info(
                "Quote-only mode: answers are the best matching sentences. For written answers install "
                "[Ollama](https://ollama.com) (`ollama pull llama3.2:3b`), set a free API key, or use LLM_PROVIDER=local."
            )
        if not h.get("models_ready", True):
            st.caption("⏳ Models are warming up - the first answer may be slower.")
        account_panel()
        if st.session_state.get("role") == "admin":
            admin_panel()
        st.divider()
        upload_section()
        st.subheader("Your documents")
        docs = _fetch_docs()
        st.session_state.docs = docs
        pending = any(d["status"] in ("queued", "processing") for d in docs)
        st.session_state.had_pending = pending
        st.fragment(run_every=2 if pending else None)(_docs_panel)()


def _refresh_role() -> None:
    """Admin-only UI is gated on the role the *server* reports now, not on what was cached at login."""
    me = api("GET", "/auth/me")
    st.session_state.role = me.json().get("role", "user") if me is not None and me.ok else "user"


def main() -> None:
    _init_state()
    if not st.session_state.token:
        login_screen()
        return
    _refresh_role()
    st.title("📚 Enterprise RAG Assistant")
    sidebar()
    chat_section()


main()
