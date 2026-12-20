"""Free LLM back-ends.

* **Ollama** - runs open models locally (llama3.2, qwen2.5 ...). No key, no cost.
* **OpenAI-compatible** - any free-tier endpoint (Groq, Google Gemini's OpenAI
  endpoint, OpenRouter free models ...). Needs a free API key.
* **Extractive** (see ``extractive.py``) - no model at all; always available.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import threading
import time
from collections.abc import Iterator
from typing import Protocol

import httpx

from ..config import Settings

log = logging.getLogger(__name__)

Message = dict[str, str]


class LLMError(Exception):
    pass


def _http_error(prefix: str, r: "httpx.Response") -> LLMError:
    try:
        body = r.text[:300]
    except Exception:
        body = ""
    return LLMError(f"{prefix}: HTTP {r.status_code} {body}".strip())


class LLMProvider(Protocol):
    name: str

    def available(self) -> bool: ...

    def generate(self, messages: list[Message], max_tokens: int | None = None) -> str: ...

    def stream(self, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]: ...


class OllamaProvider:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.name = f"ollama:{settings.ollama_model}"
        self._avail: tuple[float, bool] = (0.0, False)

    def available(self) -> bool:
        ts, val = self._avail
        if time.monotonic() - ts < 20:
            return val
        ok = False
        try:
            r = httpx.get(f"{self.s.ollama_base_url.rstrip('/')}/api/tags", timeout=2.0)
            if r.status_code == 200:
                wanted = self.s.ollama_model
                names = [m.get("name", "") for m in r.json().get("models", [])]
                ok = any(
                    n == wanted
                    or n.startswith(wanted)
                    or (":" not in wanted and n.split(":")[0] == wanted)
                    for n in names
                )
                if not ok:
                    log.warning("Ollama is running but model '%s' is not pulled. "
                                "Run: ollama pull %s", wanted, wanted)
        except (httpx.HTTPError, ValueError):
            ok = False
        self._avail = (time.monotonic(), ok)
        return ok

    def _payload(self, messages: list[Message], max_tokens: int | None, stream: bool) -> dict:
        return {
            "model": self.s.ollama_model,
            "messages": messages,
            "stream": stream,
            "keep_alive": "30m",
            "options": {
                "temperature": self.s.llm_temperature,
                "num_predict": max_tokens or self.s.llm_max_tokens,
                "num_ctx": 4096,
            },
        }

    def generate(self, messages: list[Message], max_tokens: int | None = None) -> str:
        try:
            r = httpx.post(
                f"{self.s.ollama_base_url.rstrip('/')}/api/chat",
                json=self._payload(messages, max_tokens, False),
                timeout=self.s.llm_timeout_seconds,
            )
            if r.status_code >= 400:
                raise _http_error("Ollama request failed", r)
            return str(r.json()["message"]["content"]).strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            self._avail = (0.0, False)
            raise LLMError(f"Ollama request failed: {exc}") from exc

    def stream(self, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]:
        try:
            with httpx.stream(
                "POST",
                f"{self.s.ollama_base_url.rstrip('/')}/api/chat",
                json=self._payload(messages, max_tokens, True),
                timeout=self.s.llm_timeout_seconds,
            ) as r:
                if r.status_code >= 400:
                    r.read()
                    raise _http_error("Ollama stream failed", r)
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        break
        except (httpx.HTTPError, ValueError) as exc:
            self._avail = (0.0, False)
            raise LLMError(f"Ollama stream failed: {exc}") from exc


class OpenAICompatProvider:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.name = f"openai_compat:{settings.openai_model}"

    def available(self) -> bool:
        return bool(self.s.openai_api_key)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.s.openai_api_key}", "Content-Type": "application/json"}

    def _body(self, messages: list[Message], max_tokens: int | None, stream: bool) -> dict:
        return {
            "model": self.s.openai_model,
            "messages": messages,
            "temperature": self.s.llm_temperature,
            "max_tokens": max_tokens or self.s.llm_max_tokens,
            "stream": stream,
        }

    def generate(self, messages: list[Message], max_tokens: int | None = None) -> str:
        try:
            r = httpx.post(
                f"{self.s.openai_base_url.rstrip('/')}/chat/completions",
                headers=self._headers(),
                json=self._body(messages, max_tokens, False),
                timeout=self.s.llm_timeout_seconds,
            )
            if r.status_code >= 400:
                raise _http_error("LLM request failed", r)
            return str(r.json()["choices"][0]["message"]["content"]).strip()
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

    def stream(self, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]:
        try:
            with httpx.stream(
                "POST",
                f"{self.s.openai_base_url.rstrip('/')}/chat/completions",
                headers=self._headers(),
                json=self._body(messages, max_tokens, True),
                timeout=self.s.llm_timeout_seconds,
            ) as r:
                if r.status_code >= 400:
                    r.read()
                    raise _http_error("LLM stream failed", r)
                for line in r.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    delta = json.loads(payload)["choices"][0].get("delta", {})
                    piece = delta.get("content") or ""
                    if piece:
                        yield piece
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"LLM stream failed: {exc}") from exc


class LocalHFProvider:
    """Small open model run in-process with Hugging Face transformers (CPU).

    No extra software needed (unlike Ollama) but slower; pick it explicitly with
    ``LLM_PROVIDER=local``. Downloads the model once (~3 GB for the 1.5B default;
    use ``LOCAL_MODEL=Qwen/Qwen2.5-0.5B-Instruct`` for ~1 GB).
    """

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.name = f"local:{settings.local_model}"
        self._tok = None
        self._model = None
        self._failed = False
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()

    def available(self) -> bool:
        if self._failed:
            return False
        if self._model is not None:
            return True
        return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None

    def load(self) -> bool:
        if self._model is not None:
            return True
        with self._load_lock:
            if self._model is not None:
                return True
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer

                log.info("Loading local LLM %s ...", self.s.local_model)
                tok = AutoTokenizer.from_pretrained(self.s.local_model)
                tok.truncation_side = "left"  # keep the question at the end if the prompt is cut
                self._tok = tok
                self._model = AutoModelForCausalLM.from_pretrained(self.s.local_model)
                self._model.eval()
                return True
            except Exception as exc:
                self._failed = True
                log.warning("Local LLM unavailable (%s).", exc)
                return False

    def _inputs(self, messages: list[Message]):  # type: ignore[no-untyped-def]
        prompt = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  # type: ignore[union-attr]
        return self._tok(prompt, return_tensors="pt", truncation=True, max_length=3072)  # type: ignore[misc]

    def generate(self, messages: list[Message], max_tokens: int | None = None) -> str:
        if not self.load():
            raise LLMError("local model could not be loaded")
        try:
            import torch

            inputs = self._inputs(messages)
            with self._gen_lock, torch.no_grad():
                out = self._model.generate(  # type: ignore[union-attr]
                    **inputs,
                    max_new_tokens=max_tokens or self.s.llm_max_tokens,
                    do_sample=False,
                    pad_token_id=self._tok.eos_token_id,  # type: ignore[union-attr]
                )
            return str(self._tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)).strip()  # type: ignore[union-attr]
        except Exception as exc:
            raise LLMError(f"local generation failed: {exc}") from exc

    def stream(self, messages: list[Message], max_tokens: int | None = None) -> Iterator[str]:
        if not self.load():
            raise LLMError("local model could not be loaded")
        try:
            from transformers import TextIteratorStreamer

            inputs = self._inputs(messages)
            streamer = TextIteratorStreamer(self._tok, skip_prompt=True, skip_special_tokens=True)  # type: ignore[arg-type]
            kwargs = dict(
                **inputs, streamer=streamer, do_sample=False,
                max_new_tokens=max_tokens or self.s.llm_max_tokens,
                pad_token_id=self._tok.eos_token_id,  # type: ignore[union-attr]
            )

            def run() -> None:
                import torch

                with self._gen_lock, torch.no_grad():
                    self._model.generate(**kwargs)  # type: ignore[union-attr]

            threading.Thread(target=run, daemon=True).start()
            yield from streamer
        except Exception as exc:
            raise LLMError(f"local streaming failed: {exc}") from exc


class LLMRouter:
    """Chooses the best *available* free provider; ``None`` => extractive mode."""

    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._ollama = OllamaProvider(settings)
        self._compat = OpenAICompatProvider(settings)
        self._local = LocalHFProvider(settings)
        self._gemini = OpenAICompatProvider(settings.with_overrides(
            openai_api_key=settings.gemini_api_key, openai_model=settings.gemini_model,
            openai_base_url=settings.gemini_base_url.rstrip("/") + "/openai",
        ))
        self._gemini.name = f"gemini:{settings.gemini_model}"

    def current(self) -> LLMProvider | None:
        mode = self.s.llm_provider.lower()
        if mode == "extractive":
            return None
        if mode == "ollama":
            return self._ollama if self._ollama.available() else None
        if mode == "openai_compat":
            return self._compat if self._compat.available() else None
        if mode == "local":
            return self._local if self._local.available() else None
        if mode == "gemini":
            return self._gemini if self._gemini.available() else None
        for p in (self._ollama, self._gemini, self._compat):  # auto
            if p.available():
                return p
        return None

    def warm(self) -> None:
        """Pre-load an in-process model so the first answer is not slow."""
        if self.s.llm_provider.lower() == "local" and self._local.available():
            self._local.load()

    def diagnose(self) -> str:
        """Human-readable reason why no LLM is active (used by the admin LLM test)."""
        mode = self.s.llm_provider.lower()
        if mode == "extractive":
            return "LLM_PROVIDER=extractive (no model by design)"
        if mode == "gemini" and not self.s.gemini_api_key:
            return "LLM_PROVIDER=gemini but GEMINI_API_KEY is empty"
        if mode == "openai_compat" and not self.s.openai_api_key:
            return "LLM_PROVIDER=openai_compat but OPENAI_API_KEY is empty"
        if mode == "ollama":
            return f"Ollama not reachable at {self.s.ollama_base_url} or model {self.s.ollama_model} not pulled"
        if mode == "local":
            return "LLM_PROVIDER=local but transformers/torch are not installed"
        return "auto: no Ollama, no GEMINI_API_KEY, no OPENAI_API_KEY"

    def describe(self) -> str:
        p = self.current()
        return p.name if p else "extractive (no LLM)"
