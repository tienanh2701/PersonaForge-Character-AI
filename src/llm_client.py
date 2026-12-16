"""Local LLM client supporting OpenAI-compatible llama-server with streaming and Ollama fallback."""

from __future__ import annotations

import json
import time
from typing import Any, Iterator

import requests

from src.config import (
    DEFAULT_FREQUENCY_PENALTY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PRESENCE_PENALTY,
    DEFAULT_REPEAT_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TIMEOUT,
    OLLAMA_FALLBACK_MODEL,
    OLLAMA_FALLBACK_URL,
)


class LLMClient:
    """HTTP client for local llama-server (/v1/chat/completions) with Ollama fallback."""

    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        api_key: str = LLM_API_KEY,
        timeout: float = LLM_TIMEOUT,
        allow_ollama_fallback: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.allow_ollama_fallback = allow_ollama_fallback
        self.session = requests.Session()
        lower_url = self.base_url.lower()
        if any(host in lower_url for host in ("127.0.0.1", "localhost", "[::1]")):
            self.session.trust_env = False
        self._active_backend: str = "ollama" if "/api" in self.base_url else "llama-server"
        self._resolved_model: str = model

    @property
    def root_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3]
        return self.base_url

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _probe_openai(self, timeout: float = 2.5) -> dict[str, Any]:
        try:
            r = self.session.get(f"{self.root_url}/health", timeout=timeout)
            if r.status_code == 200:
                payload = (
                    r.json()
                    if r.headers.get("content-type", "").startswith("application/json")
                    else {}
                )
                status_str = str(payload.get("status", "ok")).lower()
                if status_str in ("ok", "no slot available", "healthy", ""):
                    model_name = self._fetch_openai_model_name(timeout=timeout) or self.model
                    self._resolved_model = model_name
                    self._active_backend = "llama-server"
                    return {
                        "ok": True,
                        "url": self.base_url,
                        "model": model_name,
                        "backend": "llama-server",
                        "error": None,
                    }
        except Exception:
            pass

        try:
            r = self.session.get(f"{self.base_url}/models", timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                models = data.get("data", [])
                model_name = models[0].get("id", self.model) if models else self.model
                self._resolved_model = model_name
                self._active_backend = "llama-server"
                return {
                    "ok": True,
                    "url": self.base_url,
                    "model": model_name,
                    "backend": "llama-server",
                    "error": None,
                }
        except Exception as exc:
            return {
                "ok": False,
                "url": self.base_url,
                "model": self.model,
                "backend": "llama-server",
                "error": str(exc),
            }

        return {
            "ok": False,
            "url": self.base_url,
            "model": self.model,
            "backend": "llama-server",
            "error": f"LLM server at {self.base_url} did not return 200 OK.",
        }

    def _fetch_openai_model_name(self, timeout: float = 2.0) -> str | None:
        try:
            r = self.session.get(f"{self.base_url}/models", timeout=timeout)
            if r.status_code == 200:
                models = r.json().get("data", [])
                if models:
                    mid = str(models[0].get("id", "")).strip()
                    if mid:
                        return mid
        except Exception:
            pass
        return None

    def _probe_ollama(self, url: str = OLLAMA_FALLBACK_URL, timeout: float = 2.0) -> dict[str, Any]:
        try:
            r = self.session.get(f"{url}/api/tags", timeout=timeout)
            if r.status_code == 200:
                models = [m.get("name", "") for m in r.json().get("models", [])]
                chosen = (
                    OLLAMA_FALLBACK_MODEL
                    if OLLAMA_FALLBACK_MODEL in models
                    else (models[0] if models else OLLAMA_FALLBACK_MODEL)
                )
                self._active_backend = "ollama"
                self._resolved_model = chosen
                return {
                    "ok": True,
                    "url": url,
                    "model": chosen,
                    "backend": "ollama",
                    "error": None,
                }
        except Exception as exc:
            return {
                "ok": False,
                "url": url,
                "model": OLLAMA_FALLBACK_MODEL,
                "backend": "ollama",
                "error": str(exc),
            }
        return {
            "ok": False,
            "url": url,
            "model": OLLAMA_FALLBACK_MODEL,
            "backend": "ollama",
            "error": "Ollama did not return 200 OK.",
        }

    def check_health(self, timeout: float = 2.5) -> dict[str, Any]:
        """Verify whether the primary llama-server (or Ollama fallback) is reachable."""
        primary = self._probe_openai(timeout=timeout)
        if primary["ok"]:
            return primary
        if self.allow_ollama_fallback:
            fallback = self._probe_ollama(timeout=timeout)
            if fallback["ok"]:
                return fallback
        return primary

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        top_p: float = DEFAULT_TOP_P,
        repeat_penalty: float = DEFAULT_REPEAT_PENALTY,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run a non-streaming chat completion call."""
        t0 = time.perf_counter()

        if self._active_backend != "ollama":
            try:
                return self._chat_openai(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    stop=stop,
                    t0=t0,
                )
            except requests.RequestException as primary_exc:
                if self.allow_ollama_fallback:
                    probe = self._probe_ollama(timeout=2.0)
                    if probe["ok"]:
                        return self._chat_ollama(
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            top_p=top_p,
                            repeat_penalty=repeat_penalty,
                            stop=stop,
                            t0=t0,
                        )
                raise RuntimeError(
                    f"Cannot reach local LLM server at {self.base_url}: {primary_exc}. "
                    "Please start llama-server.exe on port 8081."
                ) from primary_exc

        return self._chat_ollama(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            stop=stop,
            t0=t0,
        )

    def _chat_openai(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        top_p: float,
        repeat_penalty: float,
        stop: list[str] | None,
        t0: float,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
            "presence_penalty": DEFAULT_PRESENCE_PENALTY,
            "frequency_penalty": DEFAULT_FREQUENCY_PENALTY,
            "stream": False,
        }
        if stop:
            payload["stop"] = stop

        resp = self.session.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        content = ""
        choices = data.get("choices") or []
        if choices:
            content = str(choices[0].get("message", {}).get("content") or "").strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        actual_model = str(data.get("model") or self._resolved_model or self.model)
        self._resolved_model = actual_model
        return {
            "text": content,
            "ttft_ms": round(elapsed_ms, 1),
            "latency_ms": round(elapsed_ms, 1),
            "model": actual_model,
            "backend": "llama-server",
            "usage": data.get("usage") or {},
        }

    def _chat_ollama(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        top_p: float,
        repeat_penalty: float,
        stop: list[str] | None,
        t0: float,
    ) -> dict[str, Any]:
        model_name = self._resolved_model or OLLAMA_FALLBACK_MODEL
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
        }
        if stop:
            options["stop"] = stop

        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        resp = self.session.post(
            f"{OLLAMA_FALLBACK_URL}/api/chat",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        content = str(data.get("message", {}).get("content") or "").strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": content,
            "ttft_ms": round(elapsed_ms, 1),
            "latency_ms": round(elapsed_ms, 1),
            "model": model_name,
            "backend": "ollama",
            "usage": {
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "completion_tokens": data.get("eval_count", 0),
            },
        }

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        top_p: float = DEFAULT_TOP_P,
        repeat_penalty: float = DEFAULT_REPEAT_PENALTY,
        stop: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream chat completion tokens, yielding {'token': str} and final {'done': True, ...}."""
        t0 = time.perf_counter()

        if self._active_backend != "ollama":
            try:
                yield from self._chat_stream_openai(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    repeat_penalty=repeat_penalty,
                    stop=stop,
                    t0=t0,
                )
                return
            except requests.RequestException as primary_exc:
                if self.allow_ollama_fallback:
                    probe = self._probe_ollama(timeout=2.0)
                    if probe["ok"]:
                        yield from self._chat_stream_ollama(
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            top_p=top_p,
                            repeat_penalty=repeat_penalty,
                            stop=stop,
                            t0=t0,
                        )
                        return
                raise RuntimeError(
                    f"Cannot reach local LLM server at {self.base_url}: {primary_exc}. "
                    "Please start llama-server.exe on port 8081."
                ) from primary_exc

        yield from self._chat_stream_ollama(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            stop=stop,
            t0=t0,
        )

    def _chat_stream_openai(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        top_p: float,
        repeat_penalty: float,
        stop: list[str] | None,
        t0: float,
    ) -> Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
            "presence_penalty": DEFAULT_PRESENCE_PENALTY,
            "frequency_penalty": DEFAULT_FREQUENCY_PENALTY,
            "stream": True,
        }
        if stop:
            payload["stop"] = stop

        parts: list[str] = []
        ttft_ms: float | None = None

        with self.session.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            resp.encoding = "utf-8"

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                token = delta.get("content")
                if token:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    parts.append(token)
                    yield {"token": token}

        total_ms = (time.perf_counter() - t0) * 1000.0
        yield {
            "done": True,
            "text": "".join(parts),
            "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 1),
            "latency_ms": round(total_ms, 1),
            "model": self._resolved_model or self.model,
            "backend": "llama-server",
        }

    def _chat_stream_ollama(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        top_p: float,
        repeat_penalty: float,
        stop: list[str] | None,
        t0: float,
    ) -> Iterator[dict[str, Any]]:
        model_name = self._resolved_model or OLLAMA_FALLBACK_MODEL
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "top_p": top_p,
            "repeat_penalty": repeat_penalty,
        }
        if stop:
            options["stop"] = stop

        payload = {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        parts: list[str] = []
        ttft_ms: float | None = None

        with self.session.post(
            f"{OLLAMA_FALLBACK_URL}/api/chat",
            json=payload,
            timeout=self.timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()
            resp.encoding = "utf-8"

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                token = (chunk.get("message") or {}).get("content")
                if token:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    parts.append(token)
                    yield {"token": token}
                if chunk.get("done"):
                    break

        total_ms = (time.perf_counter() - t0) * 1000.0
        yield {
            "done": True,
            "text": "".join(parts),
            "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 1),
            "latency_ms": round(total_ms, 1),
            "model": model_name,
            "backend": "ollama",
        }
