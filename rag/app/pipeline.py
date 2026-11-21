"""build_index: ingest > enrich > embed > upsert, then write the index report.

The index report records which embedding model built the index (checked at query time), unit counts per type,
rejected units, failed OCR pages and timings. It feeds Layer C.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import Settings, get_settings
from .enrich import Enricher
from .ingest import LoadResult, default_loaders, make_ocr_fn
from .openrouter import OpenRouterClient, get_client
from .schemas import Rejection, Unit
from .store import get_store

log = logging.getLogger("pipeline")


def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def build_index(corpora: list[str], s: Optional[Settings] = None, client: Optional[OpenRouterClient] = None,
                limit_units: Optional[int] = None, dry_run: bool = False) -> dict[str, Any]:
    s = s or get_settings()
    probs = [p for p in s.problems() if not (dry_run and "OPENROUTER_API_KEY" in p)]
    if probs:
        raise SystemExit("Configuration problems:\n- " + "\n- ".join(probs))
    client = client or (None if dry_run else get_client())
    t_start = time.perf_counter()
    calls_before = OpenRouterClient.stats()
    timings: dict[str, float] = {}

    # ---- 1-2 ingest (route, OCR gate, extract)
    t0 = time.perf_counter()
    ocr_fn, ocr_engine = make_ocr_fn(s, client)
    results: list[LoadResult] = [ldr.load(s, ocr_fn) for ldr in default_loaders(s, corpora)]
    units: list[Unit] = [u for r in results for u in r.units]
    if limit_units:
        units = units[:limit_units]
    timings["ingest_s"] = round(time.perf_counter() - t0, 2)
    log.info("ingested %d units from %s", len(units), corpora)

    # gold questions live next to the corpus
    gold = [g for r in results for g in r.gold]
    if gold:
        (s.data_dir / "qa.json").write_text(json.dumps(gold, indent=2, ensure_ascii=False))

    # ---- 3 enrich
    t0 = time.perf_counter()
    enricher = Enricher(s, client)
    enriched = enricher.run(units)
    timings["enrich_s"] = round(time.perf_counter() - t0, 2)
    rejected: list[Rejection] = list(enricher.rejected)

    report: dict[str, Any] = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpora": corpora,
        "embed_model": s.embed_model,
        "dimensions": s.embed_dimensions,
        "figure_embedding": "image" if s.embed_images else "caption_text",
        "figure_text_mode": s.figure_text_mode,
        "table_text_mode": s.table_text_mode,
        "figure_parts_terms": s.figure_parts_terms,
        "vector_backend": s.vector_backend,
        "collection": s.collection,
        "ocr_engine": ocr_engine,
        "units_ingested": dict(Counter(u.type for u in units)),
        "enrichment": enricher.stats,
        "routing": [{k: v for k, v in r.items() if k != "page_detail"} for res in results for r in res.routing],
        "review_queue": [q for r in results for q in r.review_queue],
    }
    if dry_run:
        report["units_after_enrich"] = dict(Counter(u.type for u in enriched))
        report["rejected"] = [r.model_dump() for r in rejected]
        return report

    # ---- 4 embed (batched, cached) and upsert (provenance enforced at write time)
    t0 = time.perf_counter()
    vecs = client.embed_texts([u.search_text for u in enriched], kind="embed_index")  # type: ignore[union-attr]
    if s.embed_images:
        for i, u in enumerate(enriched):
            if u.type == "figure":
                vecs[i] = client.embed_image(s.data_dir / u.artefact["image_path"])  # type: ignore[union-attr]
    timings["embed_s"] = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    store = get_store(s)
    dim = int(vecs.shape[1])
    store.reset(dim)  # clean rebuild: no stale vectors from an older model or corpus
    written, store_rej = store.upsert(enriched, vecs, s.embed_model)
    rejected += store_rej
    timings["upsert_s"] = round(time.perf_counter() - t0, 2)
    timings["total_s"] = round(time.perf_counter() - t_start, 2)

    calls_after = OpenRouterClient.stats()
    report.update({
        "dimensions": dim,
        "units_indexed": store.count(),
        "units_written": written,
        "rejected": [r.model_dump() for r in rejected],
        "rejected_count": len(rejected),
        "ocr_failed_pages": len(report["review_queue"]),
        "timings": timings,
        "model_calls": {k: calls_after.get(k, 0) - calls_before.get(k, 0) for k in calls_after
                        if calls_after.get(k, 0) - calls_before.get(k, 0)},
        "index_size_bytes": _dir_size(s.qdrant_path if s.vector_backend == "qdrant-local" else s.memory_index_dir)
        if s.vector_backend != "qdrant" else None,
        "vector_bytes_estimate": int(written * dim * 4),
        "artefact_bytes": _dir_size(s.artefact_dir),
    })
    s.index_report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    # full per-page routing detail + rejected list as separate evidence files
    (s.data_dir / "routing_report.json").write_text(json.dumps(
        [r for res in results for r in res.routing], indent=2))
    (s.data_dir / "review_queue.json").write_text(json.dumps(report["review_queue"], indent=2))
    _write_units_dump(s, enriched)
    return report


def _write_units_dump(s: Settings, units: list[Unit]) -> None:
    """Human-readable dump for spot checks: provenance + what was embedded."""
    with open(s.data_dir / "units.jsonl", "w") as fh:
        for u in units:
            fh.write(json.dumps({"unit_id": u.unit_id, "type": u.type, "provenance": u.provenance.model_dump(),
                                 "search_text": u.search_text[:600], "caption_source": u.artefact.get("caption_source"),
                                 "meta": u.meta}, ensure_ascii=False) + "\n")


def embed_check(vecs: np.ndarray) -> None:
    if not np.isfinite(vecs).all():
        raise ValueError("non-finite values in embeddings")
