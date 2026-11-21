"""Model readiness: one tiny call per configured role (template T1), plus a zero-cost listing check
against OpenRouter's public model lists (no key, no request quota used)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from .config import Settings, is_free_slug
from .openrouter import ModelError, OpenRouterClient

_listing_cache: dict[str, Any] = {"t": 0.0, "chat": {}, "emb": {}}


def public_listing(s: Settings, ttl: float = 600) -> tuple[dict[str, dict], dict[str, dict]]:
    """Public, unauthenticated model lists. Cached for 10 minutes."""
    if time.time() - _listing_cache["t"] < ttl and _listing_cache["chat"]:
        return _listing_cache["chat"], _listing_cache["emb"]
    with httpx.Client(timeout=15) as h:
        chat = {m["id"]: m for m in h.get(f"{s.base_url}/models").json().get("data", [])}
        emb = {m["id"]: m for m in h.get(f"{s.base_url}/embeddings/models").json().get("data", [])}
    _listing_cache.update({"t": time.time(), "chat": chat, "emb": emb})
    return chat, emb


def listing_check(s: Settings) -> list[dict[str, Any]]:
    out = []
    try:
        chat, emb = public_listing(s)
    except Exception as e:
        return [{"role": "listing", "slug": "", "ok": False, "error": f"could not fetch public model list: {e}"}]
    for role, slug in s.model_roles().items():
        src = emb if role == "embeddings" else chat
        m = src.get(slug)
        entry: dict[str, Any] = {"role": role, "slug": slug, "listed": m is not None, "free": is_free_slug(slug)}
        if m is None:
            entry["error"] = "not listed on OpenRouter (retired or mistyped slug)"
        elif role in ("vision", "figure") and "image" not in (m.get("architecture", {}).get("input_modalities") or []):
            entry["error"] = "listed but does not accept images"
        else:
            pricing = m.get("pricing") or {}
            if any(str(pricing.get(k, "0")) not in ("0", "0.0", "") for k in ("prompt", "completion")):
                entry["error"] = f"listed but not free (pricing {pricing})"
        entry["ok"] = "error" not in entry
        out.append(entry)
    return out


def _tiny_image(s: Settings) -> Path:
    from PIL import Image

    p = s.cache_dir / "tiny_red.png"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (220, 30, 30)).save(p)
    return p


def run_model_check(s: Settings, client: OpenRouterClient, roles: Optional[list[str]] = None) -> list[dict[str, Any]]:
    """One tiny call per role. Roles sharing a slug and call type reuse one result (saves free-tier calls)."""
    roles = roles or ["embeddings", "vision", "text", "figure", "judge"]
    slugs = s.model_roles()
    done: dict[tuple[str, str], dict[str, Any]] = {}
    rows = []
    for role in roles:
        slug = slugs[role]
        kind = "embed" if role == "embeddings" else ("vision" if role in ("vision", "figure") else "chat")
        if (slug, kind) in done:
            rows.append({**done[(slug, kind)], "role": role, "note": f"same slug as {done[(slug, kind)]['role']}: not re-called"})
            continue
        t0 = time.perf_counter()
        row: dict[str, Any] = {"role": role, "slug": slug}
        try:
            if kind == "embed":
                v = client.embed_texts([f"readiness check {datetime.now().isoformat()}"], kind="check")
                row["detail"] = f"vector dim after truncation {v.shape[1]}"
            elif kind == "vision":
                r = client.vision(slug, "What colour is this square? Answer with one word.", [_tiny_image(s)],
                                  kind="check", max_tokens=300)
                row["detail"] = r.text[:60]
            else:
                r = client.chat(slug, [{"role": "user", "content": "Reply with the single word OK."}], kind="check",
                                max_tokens=300)
                row["detail"] = r.text[:60]
            row["ok"] = True
        except ModelError as e:
            row["ok"] = False
            row["error"] = str(e)
        except Exception as e:  # config problems etc.
            row["ok"] = False
            row["error"] = f"{type(e).__name__}: {e}"
        row["ms"] = round((time.perf_counter() - t0) * 1000)
        done[(slug, kind)] = row
        rows.append(row)
    prev = load_model_check(s) or {}
    merged = {r["role"]: r for r in prev.get("results", [])}
    merged.update({r["role"]: r for r in rows})  # a partial re-check keeps the other roles' last results
    result = {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": list(merged.values())}
    s.model_check_path.parent.mkdir(parents=True, exist_ok=True)
    s.model_check_path.write_text(json.dumps(result, indent=2))
    return rows


def load_model_check(s: Settings) -> Optional[dict[str, Any]]:
    try:
        return json.loads(s.model_check_path.read_text())
    except Exception:
        return None


def t1_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["| Role | Slug | Call OK? | Time (ms) | Notes / error |", "|---|---|---|---|---|"]
    for r in rows:
        note = r.get("error") or r.get("note") or r.get("detail", "")
        lines.append(f"| {r['role']} | `{r['slug']}` | {'OK' if r.get('ok') else 'FAIL'} | {r.get('ms', '')} | "
                     f"{str(note).replace('|', '/')[:120]} |")
    return "\n".join(lines)
