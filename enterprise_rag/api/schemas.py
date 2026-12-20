from typing import Any, Literal

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9_.@-]{3,64}$")
    password: str = Field(min_length=8, max_length=128)


class ChangePasswordRequest(BaseModel):
    old_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(BaseModel):
    id: int
    username: str
    role: str = "user"


class AdminUserOut(BaseModel):
    id: int
    username: str
    role: str
    disabled: int
    created_at: str
    documents: int = 0


class AuditOut(BaseModel):
    id: int
    ts: str
    user_id: int | None = None
    username: str = ""
    action: str
    detail: str = ""
    ip: str = ""


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str
    size_bytes: int
    status: str
    progress: float
    pages: int
    chunks: int
    error: str = ""
    warnings: list[str] = []
    created_at: str


class UploadResult(BaseModel):
    filename: str
    outcome: Literal["accepted", "duplicate", "rejected"]
    document: DocumentOut | None = None
    error: str = ""


class UploadResponse(BaseModel):
    results: list[UploadResult]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    doc_ids: list[str] | None = Field(default=None, max_length=500)
    # optional metadata pre-filters: {"pages": [4, 6], "element_types": ["table"], "date_from": "2026-01-01"}
    filters: dict[str, Any] | None = None


class ShareRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64)


class RoleRequest(BaseModel):
    role: Literal["admin", "user"]


class JobOut(BaseModel):
    doc_id: str
    status: str
    progress: float
    attempts: int
    max_attempts: int
    error: str = ""
    can_retry: bool = False
    mode: str = "thread"
    updated_at: str = ""


class Source(BaseModel):
    n: int
    doc_id: str
    filename: str
    page: int
    page_end: int | None = None
    section: str = ""
    element_type: str = "prose"
    ocr_used: bool = False
    score: float
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    session_id: str
    standalone_question: str
    trace: list[str]
    model: str
    metrics: dict[str, float]
    warnings: list[str] = []
    degraded: bool = False
    llm_error: str = ""
    refused: bool = False
    verification: str = ""


class SessionOut(BaseModel):
    session_id: str
    messages: int
    last_active: str
    title: str = ""


class MessageOut(BaseModel):
    role: str
    content: str
    sources: list[dict[str, Any]] = []
    created_at: str
