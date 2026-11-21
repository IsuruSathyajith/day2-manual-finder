"""The ONLY module that calls the model API (OpenRouter, OpenAI-compatible).

Responsibilities
- refuse non-free slugs (zero spend), refuse to run without a key
- throttle to the free-tier RPM and keep a persistent daily call ledger with a hard cap
- retries with backoff for transient failures, readable errors that name the model
- content-keyed caches: embeddings (sqlite) and captions (JSON) so a re-run never pays twice
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import sqlite3
import threading
import time
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .config import ConfigError, Settings, get_settings


# ------------------------------------------------------------------ errors
class ModelError(RuntimeError):
    """An upstream model problem. ``kind``: unavailable | rate_limited | upstream | empty | budget | auth."""

    def __init__(self, model: str, kind: str, message: str):
        self.model = model
        self.kind = kind
        super().__init__(f"[{model}] {kind}: {message}")

    def to_dict(self) -> dict[str, str]:
        return {"error_type": "upstream", "model": self.model, "kind": self.kind, "message": str(self)}


class BudgetExceeded(ModelError):
    pass


# ------------------------------------------------- per-request call counting
_current_counter: ContextVar[Optional[Counter]] = ContextVar("_current_counter", default=None)
_process_counter: Counter = Counter()


@contextlib.contextmanager
def track_calls() -> Iterator[Counter]:
    """Count model calls made inside this block (by kind), e.g. for Layer C 'calls per query'."""
    c: Counter = Counter()
    token = _current_counter.set(c)
    try:
        yield c
    finally:
        _current_counter.reset(token)


def _count(kind: str) -> None:
    _process_counter[kind] += 1
    c = _current_counter.get()
    if c is not None:
        c[kind] += 1


# ------------------------------------------------------- throttle + ledger
class RateLimiter:
    def __init__(self, rpm: int):
        self.interval = 60.0 / max(rpm, 1)
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._next - now
            if delay > 0:
                time.sleep(delay)
                now = time.monotonic()
            self._next = now + self.interval


class CallLedger:
    """Persistent per-UTC-day count of real requests sent (retries included), with a hard cap."""

    def __init__(self, path: Path, cap: int):
        self.path = path
        self.cap = cap
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return {}

    @staticmethod
    def today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def used_today(self) -> int:
        return int(self._load().get(self.today(), {}).get("total", 0))

    def reserve(self, model: str, kind: str) -> None:
        with self._lock:
            data = self._load()
            day = data.setdefault(self.today(), {"total": 0, "by_model": {}, "by_kind": {}})
            if self.cap > 0 and day["total"] >= self.cap:
                raise BudgetExceeded(
                    model,
                    "budget",
                    f"local daily cap reached ({day['total']}/{self.cap} calls today, UTC). The OpenRouter free tier "
                    "allows 50 requests/day without purchased credits. Cached captions/embeddings still work; "
                    "raise DAILY_CALL_CAP only if your account allows more.",
                )
            day["total"] += 1
            day["by_model"][model] = day["by_model"].get(model, 0) + 1
            day["by_kind"][kind] = day["by_kind"].get(kind, 0) + 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2))


# ------------------------------------------------------------------ caches
class EmbeddingCache:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, model TEXT, dim INT, vec BLOB)")
        self._lock = threading.Lock()

    @staticmethod
    def key(model: str, kind: str, content: str) -> str:
        return hashlib.sha256(f"{model}\x00{kind}\x00{content}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                chunk = keys[i : i + 500]
                q = f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(chunk))})"
                for k, blob in self._conn.execute(q, chunk):
                    out[k] = np.frombuffer(blob, dtype=np.float32)
        return out

    def put_many(self, model: str, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO emb VALUES (?,?,?,?)",
                [(k, model, int(v.shape[0]), v.astype(np.float32).tobytes()) for k, v in items.items()],
            )
            self._conn.commit()


class JsonCache:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        try:
            self._data: dict[str, Any] = json.loads(path.read_text())
        except Exception:
            self._data = {}

    def get(self, key: str) -> Optional[Any]:
        return self._data.get(key)

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False))


# ------------------------------------------------------------------ images
def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_data_uri(path: Path, max_side: int = 1600) -> str:
    """Downscale (long side ~1600 px) and encode as a JPEG data URI to keep requests small."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ client
@dataclass
class ChatResult:
    text: str
    model: str
    latency_ms: float


class OpenRouterClient:
    def __init__(self, settings: Optional[Settings] = None):
        self.s = settings or get_settings()
        self.limiter = RateLimiter(self.s.rpm_limit)
        self.ledger = CallLedger(self.s.cache_dir / "call_ledger.json", self.s.daily_call_cap)
        self.emb_cache = EmbeddingCache(self.s.cache_dir / "embeddings.sqlite")
        self.caption_cache = JsonCache(self.s.cache_dir / "captions.json")
        self._client = None

    # -- low level -------------------------------------------------------
    def _sdk(self):
        if self._client is None:
            key = self.s.require_key()  # missing key stops before any call
            from openai import OpenAI

            self._client = OpenAI(
                api_key=key,
                base_url=self.s.base_url,
                max_retries=0,  # we do our own, counted, retries
                timeout=self.s.request_timeout,
                default_headers={"X-Title": "multimodal-rag-lab"},
            )
        return self._client

    def _send(self, model: str, kind: str, fn):
        """Run ``fn(sdk)`` with free-slug guard, throttle, ledger, retries and readable errors."""
        import openai

        self.s.require_free_slug(model)
        sdk = self._sdk()
        last: Optional[Exception] = None
        for attempt in range(self.s.max_retries + 1):
            self.limiter.wait()
            self.ledger.reserve(model, kind)
            _count(kind)
            try:
                return fn(sdk)
            except openai.NotFoundError as e:
                raise ModelError(model, "unavailable", f"404 No endpoints found: the slug is retired or wrong. ({_msg(e)})")
            except openai.AuthenticationError as e:
                raise ModelError(model, "auth", f"401 key rejected: check OPENROUTER_API_KEY. ({_msg(e)})")
            except openai.PermissionDeniedError as e:
                raise ModelError(model, "auth", f"403 forbidden ({_msg(e)})")
            except openai.APIStatusError as e:
                code = e.status_code
                if code == 402:
                    raise ModelError(model, "auth", "402 payment required. Free models should not need credits; "
                                     "check that the slug ends in ':free'.")
                if code == 429:
                    last = e
                    ra = _retry_after(e)
                    if attempt < self.s.max_retries:
                        time.sleep(min(max(ra, 4 * 2**attempt), 60))
                        continue
                    raise ModelError(model, "rate_limited", f"429 rate limited after {attempt + 1} attempts. "
                                     "Free tier: 20 req/min and 50 (or 1,000) req/day. Try again later or switch slug.")
                if code >= 500 or code == 408:
                    last = e
                    if attempt < self.s.max_retries:
                        time.sleep(2 * 2**attempt)
                        continue
                    raise ModelError(model, "upstream", f"{code} provider error after retries ({_msg(e)})")
                raise ModelError(model, "upstream", f"{code} {_msg(e)}")
            except (openai.APIConnectionError, openai.APITimeoutError) as e:
                last = e
                if attempt < self.s.max_retries:
                    time.sleep(2 * 2**attempt)
                    continue
                raise ModelError(model, "upstream", f"connection failed after retries: {e}")
            except _EmptyBody as e:
                last = e
                if attempt < self.s.max_retries and e.retryable:
                    time.sleep(2 * 2**attempt)
                    continue
                raise ModelError(model, e.kind, str(e))
        raise ModelError(model, "upstream", f"failed: {last}")

    # -- embeddings --------------------------------------------------------
    def _postprocess(self, vec: np.ndarray) -> np.ndarray:
        """Matryoshka-style truncation to EMBED_DIMENSIONS, then L2-normalise."""
        d = self.s.embed_dimensions
        if d and vec.shape[0] > d:
            vec = vec[:d]
        n = float(np.linalg.norm(vec))
        return vec / n if n > 0 else vec

    def embed_texts(self, texts: list[str], model: Optional[str] = None, kind: str = "embed") -> np.ndarray:
        model = model or self.s.embed_model
        keys = [EmbeddingCache.key(model, "text", t) for t in texts]
        cached = self.emb_cache.get_many(list(set(keys)))
        todo: dict[str, str] = {}
        for k, t in zip(keys, texts):
            if k not in cached and k not in todo:
                todo[k] = t
        items = list(todo.items())
        for i in range(0, len(items), max(self.s.embed_batch, 1)):
            batch = items[i : i + self.s.embed_batch]
            inputs = [t for _, t in batch]

            def call(sdk, inputs=inputs):
                resp = sdk.embeddings.create(model=model, input=inputs, encoding_format="float")
                data = getattr(resp, "data", None) or []
                if len(data) != len(inputs):
                    raise _EmptyBody("upstream", f"embeddings returned {len(data)} vectors for {len(inputs)} inputs "
                                     f"({_body_error(resp)})", retryable=True)
                return [np.asarray(d.embedding, dtype=np.float32) for d in sorted(data, key=lambda d: d.index)]

            vecs = self._send(model, kind, call)
            new = {k: v for (k, _), v in zip(batch, vecs)}
            self.emb_cache.put_many(model, new)
            cached.update(new)
        return np.stack([self._postprocess(cached[k]) for k in keys]) if keys else np.zeros((0, self.s.embed_dimensions))

    def embed_image(self, path: Path, model: Optional[str] = None) -> np.ndarray:
        """Stretch (EMBED_IMAGES): embed a figure image directly with the multimodal embedder."""
        model = model or self.s.embed_model
        key = EmbeddingCache.key(model, "image", file_sha256(path))
        hit = self.emb_cache.get_many([key])
        if key in hit:
            return self._postprocess(hit[key])
        uri = image_data_uri(path, max_side=1024)

        def call(sdk):
            resp = sdk.embeddings.create(
                model=model,
                input=[{"content": [{"type": "image_url", "image_url": {"url": uri}}]}],  # type: ignore[list-item]
                encoding_format="float",
            )
            data = getattr(resp, "data", None) or []
            if not data:
                raise _EmptyBody("upstream", f"image embedding returned no vector ({_body_error(resp)})")
            return np.asarray(data[0].embedding, dtype=np.float32)

        vec = self._send(model, "embed_image", call)
        self.emb_cache.put_many(model, {key: vec})
        return self._postprocess(vec)

    # -- chat / vision -----------------------------------------------------
    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        kind: str,
        max_tokens: int = 700,
        temperature: float = 0.0,
        reasoning_off: bool = True,
    ) -> ChatResult:
        state = {"reasoning": reasoning_off}

        def call(sdk):
            extra = {"reasoning": {"enabled": False}} if state["reasoning"] else None
            t0 = time.perf_counter()
            try:
                resp = sdk.chat.completions.create(
                    model=model, messages=messages, max_tokens=max_tokens, temperature=temperature, extra_body=extra
                )
            except Exception as e:  # some models refuse the reasoning switch: retry once without it
                import openai

                if state["reasoning"] and isinstance(e, openai.BadRequestError) and "reason" in str(e).lower():
                    state["reasoning"] = False
                    raise _EmptyBody("upstream", "model rejected reasoning switch; retrying without it", retryable=True)
                raise
            choices = getattr(resp, "choices", None) or []
            if not choices:
                raise _EmptyBody("upstream", f"no choices in response ({_body_error(resp)})", retryable=True)
            text = (choices[0].message.content or "").strip()
            if not text:
                # Reasoning models can burn the whole budget thinking: treat empty output as a bug to catch.
                raise _EmptyBody("empty", f"empty completion (finish_reason={choices[0].finish_reason}); "
                                 "reasoning may have consumed max_tokens", retryable=True)
            return ChatResult(text=text, model=model, latency_ms=(time.perf_counter() - t0) * 1000)

        return self._send(model, kind, call)

    def vision(self, model: str, prompt: str, image_paths: list[Path], *, kind: str, max_tokens: int = 700,
               system: Optional[str] = None) -> ChatResult:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            content.append({"type": "image_url", "image_url": {"url": image_data_uri(p)}})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        return self.chat(model, messages, kind=kind, max_tokens=max_tokens)

    def caption(self, image_path: Path, prompt: str, prompt_version: str) -> dict[str, Any]:
        """Caption with VISION_MODEL then fallbacks; cached by image hash + prompt version (one call per figure)."""
        key = f"{file_sha256(image_path)}:{prompt_version}"
        hit = self.caption_cache.get(key)
        if hit and hit.get("caption"):
            return {**hit, "cached": True}
        errors: list[str] = []
        for model in [self.s.vision_model, *self.s.vision_fallbacks]:
            try:
                res = self.vision(model, prompt, [image_path], kind="caption", max_tokens=600)
                entry = {"caption": res.text, "model": model, "image": str(image_path.name),
                         "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
                self.caption_cache.put(key, entry)
                return {**entry, "cached": False}
            except BudgetExceeded:
                raise
            except ModelError as e:
                errors.append(str(e))
        raise ModelError(self.s.vision_model, "upstream", "all vision models failed: " + " | ".join(errors))

    @staticmethod
    def stats() -> dict[str, int]:
        return dict(_process_counter)


class _EmptyBody(Exception):
    def __init__(self, kind: str, message: str, retryable: bool = False):
        self.kind = kind
        self.retryable = retryable
        super().__init__(message)


def _msg(e: Exception) -> str:
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message", err))[:300]
    return str(e)[:300]


def _retry_after(e: Exception) -> float:
    try:
        return float(e.response.headers.get("retry-after", 0))  # type: ignore[attr-defined]
    except Exception:
        return 0.0


def _body_error(resp: Any) -> str:
    extra = getattr(resp, "model_extra", None) or {}
    err = extra.get("error")
    return json.dumps(err)[:300] if err else "no error body"


_default: Optional[OpenRouterClient] = None
_default_lock = threading.Lock()


def get_client() -> OpenRouterClient:
    global _default
    with _default_lock:
        if _default is None:
            _default = OpenRouterClient()
        return _default


__all__ = [
    "OpenRouterClient", "ModelError", "BudgetExceeded", "ConfigError", "get_client", "track_calls", "file_sha256",
]
