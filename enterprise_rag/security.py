"""Password hashing (stdlib scrypt) and OAuth2/JWT helpers (PyJWT)."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, hash_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt_hex),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(hash_hex) // 2,
        )
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


# A pre-computed hash used to equalise timing when the user does not exist.
DUMMY_HASH = hash_password("not-a-real-password")


class TokenError(Exception):
    """Raised when a JWT is missing, malformed, expired or tampered with."""


def create_access_token(
    user_id: int, username: str, secret: str, algorithm: str, minutes: int, version: int = 0
) -> tuple[str, int]:
    import jwt

    now = datetime.now(timezone.utc)
    expires = now + timedelta(minutes=minutes)
    payload = {
        "sub": str(user_id),
        "username": username,
        "ver": version,
        "iat": int(now.timestamp()),
        "exp": int(expires.timestamp()),
    }
    token = jwt.encode(payload, secret, algorithm=algorithm)
    if isinstance(token, bytes):  # PyJWT < 2 compatibility
        token = token.decode("ascii")
    return token, minutes * 60


def decode_token_payload(token: str, secret: str, algorithm: str) -> tuple[int, int]:
    """Return ``(user_id, token_version)`` or raise :class:`TokenError`."""
    import jwt

    try:
        payload = jwt.decode(token, secret, algorithms=[algorithm], options={"require": ["exp", "sub"]})
        return int(payload["sub"]), int(payload.get("ver", 0))
    except (jwt.PyJWTError, ValueError, KeyError) as exc:
        raise TokenError(str(exc)) from exc


def decode_access_token(token: str, secret: str, algorithm: str) -> int:
    """Return the user id encoded in ``token`` or raise :class:`TokenError`."""
    return decode_token_payload(token, secret, algorithm)[0]


class SlidingWindowLimiter:
    """Small in-process rate limiter (per key, N events per window)."""

    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self.limit = limit
        self.window = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            q = self._events[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


class LoginThrottle:
    """Locks a username/IP pair out after repeated failed logins."""

    def __init__(self, max_failures: int, lockout_seconds: int) -> None:
        self.max_failures = max_failures
        self.lockout = lockout_seconds
        self._failures: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> list[float]:
        recent = [t for t in self._failures[key] if now - t < self.lockout]
        self._failures[key] = recent
        return recent

    def blocked(self, key: str) -> bool:
        if self.max_failures <= 0:
            return False
        with self._lock:
            return len(self._prune(key, time.monotonic())) >= self.max_failures

    def record_failure(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            self._prune(key, now).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


class DBLoginThrottle:
    """Failed-login lock-out stored in SQLite, so it holds across worker processes."""

    def __init__(self, db, max_failures: int, lockout_seconds: int) -> None:  # type: ignore[no-untyped-def]
        self.db, self.max_failures, self.lockout = db, max_failures, lockout_seconds

    def blocked(self, key: str) -> bool:
        if self.max_failures <= 0:
            return False
        return self.db.count_login_failures(key, time.time() - self.lockout) >= self.max_failures

    def record_failure(self, key: str) -> None:
        self.db.record_login_failure(key, time.time())

    def reset(self, key: str) -> None:
        self.db.clear_login_failures(key)
