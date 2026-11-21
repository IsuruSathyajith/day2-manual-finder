"""HTTP API used by both the UI and the evaluator.

POST /query            answer + artefact + citation + sources + timings + calls
POST /retrieve_batch   generator out of the loop (Layer A); one batched embedding call
GET  /health           healthy / degraded with reasons and fixes (no model calls)
GET  /examples         clickable example questions
GET  /artefact/{id}    the real figure image / table / text, guarded to the data folder

Errors are typed: configuration (503), budget (429), upstream model (502).
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .config import ConfigError, get_settings
from .diagnostics import listing_check, load_model_check
from .generate import answer
from .openrouter import BudgetExceeded, ModelError, get_client, track_calls
from .retrieve import Retriever, citation_for, index_problem, load_index_report
from .schemas import QueryRequest, QueryResponse
from .store import get_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("server")
s = get_settings()
app = FastAPI(title="Multimodal manual RAG", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=s.cors_origins, allow_methods=["GET", "POST"], allow_headers=["*"])

_state: dict[str, Any] = {"last_upstream_error": None}
UNIT_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,200}$")


def _retriever() -> Retriever:
    return Retriever(s, get_store(s), get_client())


# ------------------------------------------------------------ error types
@app.exception_handler(BudgetExceeded)
def _budget(_: Request, e: BudgetExceeded):
    _state["last_upstream_error"] = {**e.to_dict(), "at": time.time()}
    return JSONResponse(status_code=429, content={**e.to_dict(), "error_type": "budget"})


@app.exception_handler(ModelError)
def _upstream(_: Request, e: ModelError):
    _state["last_upstream_error"] = {**e.to_dict(), "at": time.time()}
    return JSONResponse(status_code=502, content=e.to_dict())


@app.exception_handler(ConfigError)
def _config(_: Request, e: ConfigError):
    return JSONResponse(status_code=503, content={"error_type": "configuration", "message": str(e)})


# ------------------------------------------------------------------ query
@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    _raise_config_problems()
    t0 = time.perf_counter()
    with track_calls() as calls:
        hits = _retriever().search(req.question, k=req.k, type_filter=req.type_filter)
        t_ret = (time.perf_counter() - t0) * 1000
        timings = {"retrieval": round(t_ret, 1)}
        resp = answer(req.question, hits, s, get_client(), generate=req.generate, timings=timings)
    resp.timings_ms["total"] = round((time.perf_counter() - t0) * 1000, 1)
    resp.calls = dict(calls)
    resp.models = {**resp.models, "embeddings": s.embed_model}
    if resp.error:
        _state["last_upstream_error"] = {**resp.error, "at": time.time()}
    elif resp.status == "answered":
        _state["last_upstream_error"] = None
    return resp


class BatchRequest(BaseModel):
    questions: list[str] = Field(min_length=1, max_length=500)
    k: int = Field(default=10, ge=1, le=50)
    type_filter: Optional[str] = None
    hybrid_alpha: Optional[float] = None


@app.post("/retrieve_batch")
def retrieve_batch(req: BatchRequest) -> dict[str, Any]:
    _raise_config_problems()
    t0 = time.perf_counter()
    with track_calls() as calls:
        res = _retriever().search_many(req.questions, k=req.k, type_filter=req.type_filter, alpha=req.hybrid_alpha)
    return {
        "results": [[{"rank": h.rank, "unit_id": h.unit_id, "type": h.type, "score": h.score,
                      "document": h.payload.get("document"), "page": h.payload.get("page"),
                      "citation": h.citation} for h in hits] for hits in res],
        "timings_ms": {"retrieval_total": round((time.perf_counter() - t0) * 1000, 1)},
        "calls": dict(calls),
    }


def _raise_config_problems() -> None:
    probs = s.problems()
    if probs:
        raise ConfigError("; ".join(probs))
    why = index_problem(s)
    if why:
        raise ConfigError(why)


# ----------------------------------------------------------------- health
@app.get("/health")
def health(models: bool = True) -> dict[str, Any]:
    problems: list[dict[str, str]] = []
    for p in s.problems():
        problems.append({"reason": p, "fix": "edit rag/.env and restart the API"})
    why = index_problem(s)
    if why:
        problems.append({"reason": why, "fix": "cd rag && python -m scripts.build_index"})
    try:
        ok, msg = get_store(s).health()
    except Exception as e:
        ok, msg = False, str(e)
    if not ok:
        problems.append({"reason": f"vector store unavailable: {msg}", "fix": "docker compose up -d (or VECTOR_BACKEND=memory)"})
    listing: list[dict[str, Any]] = []
    if models:
        listing = listing_check(s)
        for r in listing:
            if not r.get("ok"):
                problems.append({"reason": f"{r['role']} model '{r.get('slug')}': {r.get('error')}",
                                 "fix": "pick a live :free slug (python -m scripts.check_models) and update rag/.env"})
    check = load_model_check(s)
    if check:
        live = s.model_roles()
        for r in check.get("results", []):
            if not r.get("ok") and live.get(r["role"]) == r["slug"]:
                problems.append({"reason": f"last readiness check FAILED for {r['role']} ({r['slug']}): {r.get('error', '')[:200]}",
                                 "fix": "re-run python -m scripts.check_models or switch slug"})
    err = _state.get("last_upstream_error")
    if err and time.time() - err.get("at", 0) < 600:
        problems.append({"reason": f"last model call failed: {err.get('message', '')[:240]}",
                         "fix": "wait for the free-tier limit to reset or switch to a fallback slug"})
    rep = load_index_report(s) or {}
    from .openrouter import CallLedger

    ledger = CallLedger(s.cache_dir / "call_ledger.json", s.daily_call_cap)
    return {
        "status": "healthy" if not problems else "degraded",
        "problems": problems,
        "key_present": bool(s.api_key),
        "vector_store": msg,
        "index": {"embed_model": rep.get("embed_model"), "built_at": rep.get("built_at"),
                  "units": rep.get("units_indexed"), "figure_text_mode": rep.get("figure_text_mode")},
        "models": s.model_roles(),
        "model_listing": listing,
        "model_check": check,
        "calls_today": ledger.used_today(),
        "daily_call_cap": s.daily_call_cap,
    }


# --------------------------------------------------------------- examples
@app.get("/examples")
def examples() -> list[dict[str, str]]:
    out = [
        {"question": "Show the oil filter assembly and sampling valve diagram", "expect": "figure"},
        {"question": "What part number corresponds to the PLATE, CYLINDER BLK?", "expect": "table"},
    ]
    try:
        qa = json.loads((s.data_dir / "qa.json").read_text())
        vid = [g for g in qa if g.get("corpus") == "vidore" and g.get("qtype") == "text"]
        if vid:
            out.append({"question": vid[0]["question"], "expect": "text"})
        eng = [g for g in qa if g.get("corpus") == "enginuity" and g.get("category") == "included_or_separate"]
        if eng:
            out.append({"question": eng[0]["question"], "expect": "figure/table"})
    except Exception:
        pass
    out.append({"question": "What is the recommended tyre pressure for a Boeing 747 nose gear?", "expect": "abstain"})
    return out


# --------------------------------------------------------------- artefact
@app.get("/artefact/{unit_id}")
def artefact(unit_id: str, format: str = Query("auto", pattern="^(auto|image|json)$")):
    if not UNIT_ID_RE.match(unit_id):
        raise HTTPException(400, "bad unit id")
    p = get_store(s).get(unit_id)
    if p is None:
        raise HTTPException(404, f"unit {unit_id} not in the index")
    art = p.get("artefact") or {}
    if format == "json" or (format == "auto" and p["type"] != "figure"):
        return {"unit_id": unit_id, "type": p["type"], "citation": citation_for(p), "artefact": art,
                "meta": p.get("meta"), "search_text": p.get("search_text")}
    rel = art.get("image_path")
    if not rel:
        raise HTTPException(404, "this unit has no image")
    path = _safe_path(rel)
    return FileResponse(path)


def _safe_path(rel: str) -> Path:
    """Guard against reading outside the data folder (path traversal)."""
    root = s.data_dir.resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(403, "artefact path is outside the data folder or missing")
    return path
