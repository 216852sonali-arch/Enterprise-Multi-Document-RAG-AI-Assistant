"""Gemini Vision fallback: describe figure crops and turn table images into Markdown."""

from __future__ import annotations

import base64
import logging
from typing import Any

log = logging.getLogger(__name__)

PROMPT = (
    "You are indexing a document for search. Describe this image factually and compactly. "
    "If it contains a TABLE, reproduce it as a GitHub-flavoured Markdown table with every row and number. "
    "If it is a CHART, give the title, axes, series names and the key values you can read. "
    "If it is a diagram or photo, say what it shows. Output plain text only; do not invent numbers."
)


class GeminiVision:
    def __init__(self, api_key: str, base_url: str, model: str, post: Any = None) -> None:
        self.api_key, self.base_url, self.model, self._post = api_key, base_url.rstrip("/"), model, post

    def describe(self, png: bytes, hint: str = "") -> str:
        post = self._post
        if post is None:
            import httpx

            post = httpx.post
        body = {"contents": [{"parts": [
            {"text": PROMPT + (f" Context: {hint[:300]}" if hint else "")},
            {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(png).decode()}},
        ]}], "generationConfig": {"temperature": 0.0, "maxOutputTokens": 800}}
        try:
            r = post(f"{self.base_url}/models/{self.model}:generateContent",
                     headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                     json=body, timeout=60)
            if r.status_code != 200:
                log.warning("vision request failed: HTTP %s %s", r.status_code, r.text[:160])
                return ""
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except Exception as exc:  # vision is best-effort; never fail ingestion because of it
            log.warning("vision request error: %s", exc)
            return ""


def make_vision(settings: Any) -> GeminiVision | None:
    if settings.vision_enabled and settings.gemini_api_key:
        return GeminiVision(settings.gemini_api_key, settings.gemini_base_url, settings.vision_model)
    return None
