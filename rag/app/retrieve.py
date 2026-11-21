"""Stage 5: embed the query (same model as the index), vector search with optional type filter,
optional BM25 fusion for exact identifiers. Refuses to query an index built by a different embedder."""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from .config import ConfigError, Settings
from .openrouter import OpenRouterClient
from .store import VectorStore


class IndexMismatch(ConfigError):
    pass


def load_index_report(s: Settings) -> Optional[dict[str, Any]]:
    try:
        return json.loads(s.index_report_path.read_text())
    except Exception:
        return None


def index_problem(s: Settings) -> Optional[str]:
    rep = load_index_report(s)
    if rep is None:
        return "no index built yet: run `python -m scripts.build_index`"
    if rep.get("embed_model") != s.embed_model:
        return (f"index was built with '{rep.get('embed_model')}' but EMBED_MODEL is '{s.embed_model}'. "
                "Vectors from different models are not comparable: rebuild the index.")
    if int(rep.get("dimensions", 0)) != int(s.embed_dimensions or rep.get("dimensions", 0)):
        return f"index dimension {rep.get('dimensions')} != EMBED_DIMENSIONS {s.embed_dimensions}: rebuild the index"
    if rep.get("vector_backend") and rep["vector_backend"] != s.vector_backend:
        return f"index was written to backend '{rep['vector_backend']}' but VECTOR_BACKEND is '{s.vector_backend}'"
    return None


def check_index(s: Settings) -> dict[str, Any]:
    why = index_problem(s)
    if why:
        raise IndexMismatch(why)
    return load_index_report(s) or {}


def citation_for(p: dict[str, Any]) -> Optional[str]:
    if not p.get("document") or not isinstance(p.get("page"), int) or not p.get("unit_id"):
        return None
    label = (p.get("meta") or {}).get("page_label")
    tm = (p.get("meta") or {}).get("tm")
    extra = []
    if tm and tm != "unknown":
        extra.append(tm)
    if label and label != "unknown":
        extra.append(f"printed p. {label}")
    suffix = f" ({', '.join(extra)})" if extra else ""
    return f"{p['document']} › p.{p['page']}{suffix} › {p['unit_id']}"


@dataclass
class Hit:
    payload: dict[str, Any]
    score: float
    rank: int
    vector_score: float
    bm25_score: float = 0.0

    @property
    def unit_id(self) -> str:
        return self.payload.get("unit_id", "")

    @property
    def type(self) -> str:
        return self.payload.get("type", "text")

    @property
    def sourced(self) -> bool:
        return citation_for(self.payload) is not None

    @property
    def citation(self) -> Optional[str]:
        return citation_for(self.payload)


_TOKEN = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Retriever:
    def __init__(self, s: Settings, store: VectorStore, client: OpenRouterClient):
        self.s = s
        self.store = store
        self.client = client
        self._bm25 = None
        self._bm25_ids: list[str] = []
        self._bm25_lock = threading.Lock()

    # ------------------------------------------------------------- BM25
    def _bm25_index(self):
        with self._bm25_lock:
            payloads = self.store.all_payloads()
            if self._bm25 is None or len(payloads) != len(self._bm25_ids):
                from rank_bm25 import BM25Okapi

                self._bm25_ids = [p["unit_id"] for p in payloads]
                self._bm25_payloads = {p["unit_id"]: p for p in payloads}
                self._bm25 = BM25Okapi([tokenize(p.get("search_text", "")) for p in payloads])
            return self._bm25

    # ----------------------------------------------------------- search
    def search(self, question: str, k: int = 5, type_filter: Optional[str] = None) -> list[Hit]:
        return self.search_many([question], k, type_filter)[0]

    def search_many(self, questions: list[str], k: int = 5, type_filter: Optional[str] = None,
                    alpha: Optional[float] = None) -> list[list[Hit]]:
        check_index(self.s)
        vecs = self.client.embed_texts(questions, kind="embed_query")  # batched; cached by text
        alpha = self.s.hybrid_alpha if alpha is None else alpha
        return [self._search_vec(q, v, k, type_filter, alpha) for q, v in zip(questions, vecs)]

    def _search_vec(self, question: str, vec: np.ndarray, k: int, type_filter: Optional[str], alpha: float) -> list[Hit]:
        if alpha <= 0:
            res = self.store.search(vec, k, type_filter)
            return [Hit(p, sc, i + 1, sc) for i, (p, sc) in enumerate(res)]
        # hybrid: normalise both scores over a wide candidate pool, then fuse with a tunable weight
        pool = self.store.search(vec, 200, type_filter)
        vmap = {p["unit_id"]: (p, sc) for p, sc in pool}
        bm = self._bm25_index()
        raw = bm.get_scores(tokenize(question))
        bmax = float(max(raw)) if len(raw) else 0.0
        bmap = {uid: (float(s) / bmax if bmax > 0 else 0.0) for uid, s in zip(self._bm25_ids, raw)}
        vs = [sc for _, sc in pool] or [0.0]
        vmin, vmax = min(vs), max(vs)
        cands = set(vmap) | {uid for uid, s in sorted(bmap.items(), key=lambda x: -x[1])[:50] if s > 0}
        fused = []
        for uid in cands:
            p, sc = vmap.get(uid, (self._bm25_payloads.get(uid), vmin))
            if p is None or (type_filter and p.get("type") != type_filter):
                continue
            vn = (sc - vmin) / (vmax - vmin) if vmax > vmin else 0.0
            fused.append(((1 - alpha) * vn + alpha * bmap.get(uid, 0.0), p, sc, bmap.get(uid, 0.0)))
        fused.sort(key=lambda x: -x[0])
        return [Hit(p, f, i + 1, sc, b) for i, (f, p, sc, b) in enumerate(fused[:k])]
