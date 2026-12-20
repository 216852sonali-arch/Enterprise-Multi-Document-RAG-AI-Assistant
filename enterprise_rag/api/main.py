"""FastAPI application: OAuth2 password flow + JWT, document ingestion, chat."""

import hashlib
import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from .. import __version__
from ..config import Settings
from ..db import UserExistsError
from ..ingestion.parsers import SUPPORTED_EXTENSIONS, ParseError
from ..ingestion.pipeline import sanitize_filename
from ..security import (
    DUMMY_HASH,
    TokenError,
    create_access_token,
    decode_token_payload,
    hash_password,
    verify_password,
)
from ..obs import log_event, rid_var, setup_logging
from ..retrieval.access import Filters
from ..services import Services
from .schemas import (
    AdminUserOut,
    JobOut,
    RoleRequest,
    ShareRequest,
    AuditOut,
    ChangePasswordRequest,
    ChatRequest,
    ChatResponse,
    DocumentOut,
    MessageOut,
    RegisterRequest,
    SessionOut,
    Token,
    UploadResponse,
    UploadResult,
    UserOut,
)

log = logging.getLogger(__name__)
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="auth/token")


@dataclass
class CurrentUser:
    id: int
    username: str
    role: str = "user"


def client_ip(request: Request | None) -> str:
    try:
        return request.client.host if request is not None and request.client else ""
    except AttributeError:
        return ""


# ----------------------------------------------------------------- dependencies
def get_services(request: Request) -> Services:
    return request.app.state.services  # type: ignore[no-any-return]


def get_current_user(
    token: str = Depends(oauth2_scheme), svc: Services = Depends(get_services)
) -> CurrentUser:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        user_id, version = decode_token_payload(token, svc.jwt_secret, svc.settings.jwt_algorithm)
    except TokenError:
        raise unauthorized from None
    row = svc.db.get_user(user_id)
    if row is None or row.get("disabled") or int(row.get("token_version", 0)) != version:
        raise unauthorized
    return CurrentUser(id=row["id"], username=row["username"], role=row.get("role", "user"))


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Administrator access required.")
    return user


def rate_limited(
    user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> CurrentUser:
    if not svc.rate_limiter.allow(f"user:{user.id}"):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests - slow down.")
    return user


# ----------------------------------------------------------------------- auth
auth_router = APIRouter(prefix="/auth", tags=["auth"])


@auth_router.post("/register", response_model=UserOut, status_code=201)
def register(
    request: Request,
    body: RegisterRequest, svc: Services = Depends(get_services)
) -> UserOut:
    if not svc.settings.allow_registration and svc.db.stats()["users"] > 0:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Registration is disabled.")
    admin_name = svc.settings.admin_username.strip().lower()
    role = "admin" if admin_name and body.username.lower() == admin_name else None
    try:
        uid = svc.db.create_user(body.username, hash_password(body.password), role)
    except UserExistsError:
        raise HTTPException(status.HTTP_409_CONFLICT, "Username already taken.") from None
    created = svc.db.get_user(uid) or {}
    svc.db.add_audit(uid, body.username, "register", f"role={created.get('role', 'user')}", client_ip(request))
    return UserOut(id=uid, username=body.username, role=created.get("role", "user"))


@auth_router.post("/token", response_model=Token)
def login(
    request: Request,
    form: OAuth2PasswordRequestForm = Depends(),
    svc: Services = Depends(get_services),
) -> Token:
    ip = request.client.host if request.client else "unknown"
    key = f"{form.username.lower()}|{ip}"
    if svc.login_throttle.blocked(key):
        svc.db.add_audit(None, form.username, "login_blocked", "", ip)
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many failed logins. Try later.")
    row = svc.db.get_user_by_name(form.username)
    ok = verify_password(form.password, row["password_hash"] if row else DUMMY_HASH)
    if not row or not ok:
        svc.login_throttle.record_failure(key)
        svc.db.add_audit(row["id"] if row else None, form.username, "login_failed", "", ip)
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if row.get("disabled"):
        svc.db.add_audit(row["id"], row["username"], "login_denied_disabled", "", ip)
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account has been disabled.")
    svc.login_throttle.reset(key)
    svc.db.add_audit(row["id"], row["username"], "login", "", ip)
    s = svc.settings
    token, expires = create_access_token(
        row["id"], row["username"], svc.jwt_secret, s.jwt_algorithm, s.access_token_minutes,
        int(row.get("token_version", 0)),
    )
    return Token(access_token=token, expires_in=expires)


@auth_router.post("/change-password", status_code=204)
def change_password(
    request: Request,
    body: ChangePasswordRequest,
    user: CurrentUser = Depends(get_current_user),
    svc: Services = Depends(get_services),
) -> None:
    """Change the password; every token issued before this call stops working."""
    row = svc.db.get_user(user.id)
    if row is None or not verify_password(body.old_password, row["password_hash"]):
        svc.db.add_audit(user.id, user.username, "change_password_failed", "", client_ip(request))
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Current password is incorrect.")
    svc.db.change_password(user.id, hash_password(body.new_password))
    svc.db.add_audit(user.id, user.username, "change_password", "", client_ip(request))


@auth_router.get("/me", response_model=UserOut)
def me(user: CurrentUser = Depends(get_current_user)) -> UserOut:
    return UserOut(id=user.id, username=user.username, role=user.role)


# ------------------------------------------------------------------ documents
docs_router = APIRouter(prefix="/documents", tags=["documents"])


class _TooLarge(Exception):
    pass


@docs_router.post("", response_model=UploadResponse, status_code=202)
def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    user: CurrentUser = Depends(rate_limited),
    svc: Services = Depends(get_services),
) -> UploadResponse:
    """Upload one or many files. Large files are streamed to disk in 1 MiB blocks
    and indexed in the background - poll ``GET /documents`` for progress."""
    s = svc.settings
    results: list[UploadResult] = []
    for f in files:
        name = sanitize_filename(f.filename or "upload")
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            results.append(UploadResult(
                filename=name, outcome="rejected",
                error=f"Unsupported file type '{ext or 'none'}'. "
                      f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            ))
            continue
        tmp = s.upload_path / f"{uuid.uuid4().hex}{ext}"
        digest = hashlib.sha256()
        size = 0
        try:
            with open(tmp, "wb") as out:
                while True:
                    block = f.file.read(1 << 20)
                    if not block:
                        break
                    size += len(block)
                    if size > s.max_upload_bytes:
                        raise _TooLarge()
                    digest.update(block)
                    out.write(block)
        except _TooLarge:
            tmp.unlink(missing_ok=True)
            results.append(UploadResult(
                filename=name, outcome="rejected", error=f"File exceeds the {s.max_upload_mb} MB limit."))
            continue
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            log.exception("Saving upload failed")
            results.append(UploadResult(filename=name, outcome="rejected", error=f"Could not save file: {exc}"))
            continue
        if size == 0:
            tmp.unlink(missing_ok=True)
            results.append(UploadResult(filename=name, outcome="rejected", error="The file is empty."))
            continue
        try:
            doc, is_new = svc.ingestion.submit(user.id, tmp, name, digest.hexdigest(), size)
        except ParseError as exc:
            results.append(UploadResult(filename=name, outcome="rejected", error=str(exc)))
            continue
        results.append(UploadResult(
            filename=name,
            outcome="accepted" if is_new else "duplicate",
            document=DocumentOut(**doc),
        ))
        svc.db.add_audit(user.id, user.username, "upload" if is_new else "upload_duplicate",
                         f"{name} ({size} bytes)", client_ip(request), doc_ids=[doc["id"]])
    return UploadResponse(results=results)


@docs_router.get("", response_model=list[DocumentOut])
def list_documents(
    user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> list[dict[str, Any]]:
    return svc.db.list_documents(user.id)


@docs_router.get("/shared/with-me")
def shared_with_me(
    user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> list[dict[str, Any]]:
    return [d for d in svc.db.allowed_documents(user.id) if d["owner_id"] != user.id]


@docs_router.get("/{doc_id}", response_model=DocumentOut)
def get_document(
    doc_id: str, user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> dict[str, Any]:
    doc = svc.db.get_document(doc_id, user.id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return doc


@docs_router.delete("/{doc_id}", status_code=204)
def delete_document(
    request: Request,
    doc_id: str,
    user: CurrentUser = Depends(rate_limited),
    svc: Services = Depends(get_services),
) -> Response:
    """Compliance delete: vectors, keyword index, tables, cached answers, shares, audit PII and the
    raw upload are purged. If a store is temporarily down the document is hidden immediately and the
    purge is retried by the housekeeping job (HTTP 202)."""
    result = svc.lifecycle.delete_document(user.id, doc_id)
    if result is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    svc.db.add_audit(user.id, user.username, "delete_document", f"{doc_id} complete={result.deleted}",
                     client_ip(request))
    if not result.deleted:
        return JSONResponse({"deleted": False, "pending_steps": result.errors,
                             "detail": "The document is hidden; remaining purge steps will be retried."}, status_code=202)
    return Response(status_code=204)


@docs_router.get("/{doc_id}/job", response_model=JobOut)
def document_job(
    doc_id: str, user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> dict[str, Any]:
    doc = svc.db.get_document(doc_id, user.id)
    if doc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    can_retry = doc["status"] == "failed" and bool(doc.get("source_path")) and Path(doc["source_path"]).exists()
    return {"doc_id": doc_id, "status": doc["status"], "progress": doc["progress"], "attempts": doc.get("attempts", 0),
            "max_attempts": svc.settings.ingest_max_attempts, "error": doc["error"], "can_retry": can_retry,
            "mode": svc.settings.ingest_mode, "updated_at": doc["updated_at"]}


@docs_router.post("/{doc_id}/retry", response_model=JobOut, status_code=202)
def retry_document(
    request: Request, doc_id: str, user: CurrentUser = Depends(rate_limited), svc: Services = Depends(get_services)
) -> dict[str, Any]:
    doc = svc.ingestion.retry(user.id, doc_id)
    if doc is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "Only failed documents whose upload is still stored can be retried; please upload again.")
    svc.db.add_audit(user.id, user.username, "retry_document", doc_id, client_ip(request), doc_ids=[doc_id])
    return document_job(doc_id, user, svc)


@docs_router.post("/{doc_id}/share", status_code=204)
def share_document(
    request: Request, doc_id: str, body: ShareRequest,
    user: CurrentUser = Depends(rate_limited), svc: Services = Depends(get_services),
) -> None:
    """Grant another user read access (RBAC: it becomes part of their ``allowed_doc_ids``)."""
    doc = svc.db.get_document(doc_id, user.id)
    target = svc.db.get_user_by_name(body.username)
    if doc is None or target is None or target["id"] == user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document or user not found")
    svc.db.share_document(doc_id, target["id"], user.id)
    svc.cache.invalidate_user(target["id"])
    svc.db.add_audit(user.id, user.username, "share_document", f"with {body.username}", client_ip(request), doc_ids=[doc_id])


@docs_router.delete("/{doc_id}/share/{user_id}", status_code=204)
def unshare_document(
    request: Request, doc_id: str, user_id: int,
    user: CurrentUser = Depends(rate_limited), svc: Services = Depends(get_services),
) -> None:
    if svc.db.get_document(doc_id, user.id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    svc.db.unshare_document(doc_id, user_id)
    svc.cache.invalidate_user(user_id)
    svc.db.add_audit(user.id, user.username, "unshare_document", f"user {user_id}", client_ip(request), doc_ids=[doc_id])


@docs_router.get("/{doc_id}/shares")
def list_document_shares(
    doc_id: str, user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> list[dict[str, Any]]:
    if svc.db.get_document(doc_id, user.id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return svc.db.list_shares(doc_id)


# ----------------------------------------------------------------------- chat
chat_router = APIRouter(prefix="/chat", tags=["chat"])


def _validated_doc_ids(svc: Services, user: CurrentUser, doc_ids: list[str] | None) -> list[str] | None:
    if not doc_ids:
        return None
    allowed = {d["id"] for d in svc.db.allowed_documents(user.id)}
    valid = [d for d in doc_ids if d in allowed]
    if not valid:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "None of the selected documents exist.")
    return valid


def _public(result: dict[str, Any], user: CurrentUser) -> dict[str, Any]:
    """Upstream error details (quota, API status, model names) are for admins only."""
    if user.role != "admin" and result.get("llm_error"):
        result = {**result, "llm_error": "AI model unavailable"}
    return result


@chat_router.post("", response_model=ChatResponse)
def chat(
    request: Request,
    body: ChatRequest,
    user: CurrentUser = Depends(rate_limited),
    svc: Services = Depends(get_services),
) -> dict[str, Any]:
    doc_ids = _validated_doc_ids(svc, user, body.doc_ids)
    session_id = body.session_id or uuid.uuid4().hex
    result = svc.agent.chat(user.id, body.question.strip(), session_id, doc_ids, Filters.from_dict(body.filters))
    return _public(result, user)


@chat_router.post("/stream")
def chat_stream(
    request: Request,
    body: ChatRequest,
    user: CurrentUser = Depends(rate_limited),
    svc: Services = Depends(get_services),
) -> StreamingResponse:
    """NDJSON stream of ``meta`` -> ``token``* -> [``replace``] -> ``done`` events."""
    doc_ids = _validated_doc_ids(svc, user, body.doc_ids)
    session_id = body.session_id or uuid.uuid4().hex
    filters = Filters.from_dict(body.filters)

    def gen() -> Iterator[bytes]:
        try:
            for event in svc.agent.chat_stream(user.id, body.question.strip(), session_id, doc_ids, filters):
                if event["event"] == "done":
                    event = {**_public(event, user), "session_id": session_id}
                yield (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        except Exception:
            log.exception("chat stream failed")
            err = {"event": "error", "detail": "Something went wrong while answering. Please retry."}
            yield (json.dumps(err) + "\n").encode("utf-8")

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@chat_router.get("/sessions", response_model=list[SessionOut])
def list_sessions(
    user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> list[dict[str, Any]]:
    return svc.db.list_sessions(user.id)


@chat_router.get("/sessions/{session_id}", response_model=list[MessageOut])
def get_session(
    session_id: str, user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> list[dict[str, Any]]:
    return svc.db.get_messages(user.id, session_id, limit=200)


@chat_router.delete("/sessions/{session_id}", status_code=204)
def delete_session(
    session_id: str, user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> None:
    svc.db.delete_session(user.id, session_id)


@chat_router.get("/usage")
def my_usage(
    user: CurrentUser = Depends(get_current_user), svc: Services = Depends(get_services)
) -> dict[str, Any]:
    used = svc.quota.used(user.id)
    return {"tokens_today": used["daily"], "tokens_month": used["monthly"],
            "daily_quota": svc.settings.quota_daily_tokens, "monthly_quota": svc.settings.quota_monthly_tokens,
            "last_30_days": svc.db.usage_summary(user.id, 30)}


# ---------------------------------------------------------------------- admin
admin_router = APIRouter(prefix="/admin", tags=["admin"])


@admin_router.get("/users", response_model=list[AdminUserOut])
def admin_list_users(
    _: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services)
) -> list[dict[str, Any]]:
    return svc.db.list_users()


def _admin_target(svc: Services, admin: CurrentUser, user_id: int) -> dict[str, Any]:
    target = svc.db.get_user(user_id)
    if target is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found")
    if user_id == admin.id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "You cannot do this to your own account.")
    return target


@admin_router.post("/users/{user_id}/disable", status_code=204)
def admin_disable_user(
    request: Request,
    user_id: int, admin: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services),
) -> None:
    target = _admin_target(svc, admin, user_id)
    svc.db.set_user_disabled(user_id, True)
    svc.db.add_audit(admin.id, admin.username, "admin_disable_user", target["username"], client_ip(request))


@admin_router.post("/users/{user_id}/enable", status_code=204)
def admin_enable_user(
    request: Request,
    user_id: int, admin: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services),
) -> None:
    target = _admin_target(svc, admin, user_id)
    svc.db.set_user_disabled(user_id, False)
    svc.db.add_audit(admin.id, admin.username, "admin_enable_user", target["username"], client_ip(request))


@admin_router.delete("/users/{user_id}", status_code=204)
def admin_delete_user(
    request: Request,
    user_id: int, admin: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services),
) -> None:
    """Right-to-erasure: removes the account and every document, vector, table and message."""
    target = _admin_target(svc, admin, user_id)
    svc.purge_user(user_id)
    svc.db.add_audit(admin.id, admin.username, "admin_delete_user", target["username"], client_ip(request))


@admin_router.post("/users/{user_id}/role", status_code=204)
def admin_set_role(
    request: Request, user_id: int, body: RoleRequest,
    admin: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services),
) -> None:
    target = _admin_target(svc, admin, user_id)
    svc.db.set_role(user_id, body.role)
    svc.db.add_audit(admin.id, admin.username, "admin_set_role", f"{target['username']} -> {body.role}", client_ip(request))


@admin_router.get("/llm-test")
def admin_llm_test(_: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services)) -> dict[str, Any]:
    """One real call to the configured LLM - shows the actual upstream error (bad key, quota, wrong model)."""
    return svc.test_llm()


@admin_router.get("/usage")
def admin_usage(
    days: int = 30, _: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services)
) -> list[dict[str, Any]]:
    return svc.db.usage_summary(None, max(1, min(days, 365)))


@admin_router.get("/audit", response_model=list[AuditOut])
def admin_audit(
    limit: int = 100, offset: int = 0,
    _: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services),
) -> list[dict[str, Any]]:
    return svc.db.list_audit(max(1, min(limit, 1000)), max(0, offset))


@admin_router.get("/stats")
def admin_stats(
    _: CurrentUser = Depends(require_admin), svc: Services = Depends(get_services)
) -> dict[str, Any]:
    return {**svc.db.stats(), **svc.status()}


# ------------------------------------------------------------------------ app
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    setup_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        services = Services(settings)
        app.state.services = services
        services.warmup_async()
        yield
        services.close()

    app = FastAPI(
        title="Enterprise Multi-Document RAG Assistant",
        version=__version__,
        description="Hybrid BM25 + vector retrieval, cross-encoder re-ranking, LangGraph agent.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(auth_router)
    app.include_router(docs_router)
    app.include_router(chat_router)
    app.include_router(admin_router)

    @app.get("/health", tags=["system"])
    def health(request: Request) -> dict[str, Any]:
        svc: Services | None = getattr(request.app.state, "services", None)
        return {"status": "ok", "version": __version__, **(svc.status() if svc else {})}

    @app.get("/ready", tags=["system"])
    def ready(request: Request) -> JSONResponse:
        """Readiness: 503 when Chroma / Redis / the database are down; Gemini trouble only marks it degraded
        (the API then answers with quoted passages + a warning)."""
        svc: Services | None = getattr(request.app.state, "services", None)
        if svc is None:
            return JSONResponse({"ready": False, "detail": "starting"}, status_code=503)
        report = svc.readiness()
        return JSONResponse(report, status_code=200 if report["ready"] else 503)

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = rid_var.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            ms = (time.perf_counter() - t0) * 1000
            rid_var.reset(token)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path not in ("/health", "/ready"):
            log_event(log, "http", rid=rid, method=request.method, path=request.url.path,
                      status=response.status_code, ms=round(ms, 1))
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

    return app


# Module-level app for ``uvicorn enterprise_rag.api.main:app``
app = create_app()

