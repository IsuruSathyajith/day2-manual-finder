"""Stage 4: vector-store interface with two backends. Enforces provenance at write time (fail closed).

Backends (VECTOR_BACKEND):
  qdrant        Qdrant server (Docker, dashboard on :6333)
  qdrant-local  Qdrant embedded on disk (same API, no Docker; one process at a time)
  memory        numpy cosine search, persisted to data/memory_index/
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from .config import ConfigError, Settings
from .schemas import Rejection, Unit

log = logging.getLogger("store")
_NS = uuid.UUID("6f1c1f4e-2b0a-4a43-9a52-6a7b0f3c9d11")


class StoreUnavailable(ConfigError):
    pass


def provenance_problem(u: Unit) -> Optional[str]:
    p = u.provenance
    missing = [n for n, ok in (("document", bool(p.document)), ("page", isinstance(p.page, int) and p.page >= 1),
                               ("unit_id", bool(p.unit_id))) if not ok]
    if missing:
        return "missing provenance: " + ", ".join(missing)
    if not u.search_text.strip():
        return "empty search_text"
    return None


def unit_payload(u: Unit, embed_model: str) -> dict[str, Any]:
    return {
        "unit_id": u.unit_id,
        "type": u.type,
        "document": u.provenance.document,
        "page": u.provenance.page,
        "bbox": u.provenance.bbox,
        "source_path": u.provenance.source_path,
        "search_text": u.search_text,
        "artefact": u.artefact,
        "meta": u.meta,
        "embed_model": embed_model,
    }


class VectorStore(ABC):
    name = "base"

    def __init__(self, s: Settings):
        self.s = s

    def upsert(self, units: list[Unit], vectors: np.ndarray, embed_model: str) -> tuple[int, list[Rejection]]:
        """Write units; any unit without document > page > unit id is refused and logged."""
        rejected: list[Rejection] = []
        ok_units, ok_vecs = [], []
        for u, v in zip(units, vectors):
            why = provenance_problem(u)
            if why:
                log.warning("REJECTED at write time: %s (%s)", u.unit_id or "<no id>", why)
                rejected.append(Rejection(unit_id=u.unit_id or "<no id>", stage="store", reason=why))
                continue
            ok_units.append(u)
            ok_vecs.append(v)
        if ok_units:
            self._write([unit_payload(u, embed_model) for u in ok_units], np.stack(ok_vecs))
        return len(ok_units), rejected

    @abstractmethod
    def reset(self, dim: int) -> None: ...

    @abstractmethod
    def _write(self, payloads: list[dict[str, Any]], vectors: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, vector: np.ndarray, k: int, type_filter: Optional[str] = None) -> list[tuple[dict[str, Any], float]]: ...

    @abstractmethod
    def get(self, unit_id: str) -> Optional[dict[str, Any]]: ...

    @abstractmethod
    def all_payloads(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def count(self) -> dict[str, int]: ...

    def health(self) -> tuple[bool, str]:
        try:
            c = self.count()
            return True, f"{self.name}: {sum(c.values())} units"
        except Exception as e:
            return False, f"{self.name}: {e}"


class QdrantStore(VectorStore):
    _local_clients: dict[str, Any] = {}
    _lock = threading.Lock()

    def __init__(self, s: Settings, local: bool):
        super().__init__(s)
        from qdrant_client import QdrantClient

        self.name = "qdrant-local" if local else "qdrant"
        self.col = s.collection
        try:
            if local:
                key = str(s.qdrant_path)
                with self._lock:
                    if key not in self._local_clients:
                        s.qdrant_path.mkdir(parents=True, exist_ok=True)
                        self._local_clients[key] = QdrantClient(path=key)
                self.client = self._local_clients[key]
            else:
                self.client = QdrantClient(url=s.qdrant_url, timeout=10, check_compatibility=False)
                self.client.get_collections()
        except Exception as e:
            hint = ("another process (the API server?) holds the local Qdrant folder; stop it, or use Docker Qdrant"
                    if local else f"is Qdrant running at {s.qdrant_url}? (docker compose up -d)")
            raise StoreUnavailable(f"cannot open {self.name}: {e}. Hint: {hint}") from e

    def _exists(self) -> bool:
        return self.client.collection_exists(self.col)

    def reset(self, dim: int) -> None:
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

        if self._exists():
            self.client.delete_collection(self.col)
        self.client.create_collection(self.col, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        if self.name == "qdrant":
            self.client.create_payload_index(self.col, "type", PayloadSchemaType.KEYWORD)

    def _write(self, payloads, vectors) -> None:
        from qdrant_client.models import PointStruct

        pts = [PointStruct(id=str(uuid.uuid5(_NS, p["unit_id"])), vector=v.tolist(), payload=p)
               for p, v in zip(payloads, vectors)]
        for i in range(0, len(pts), 128):
            self.client.upsert(self.col, points=pts[i : i + 128])

    def search(self, vector, k, type_filter=None):
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        if not self._exists():
            return []
        flt = Filter(must=[FieldCondition(key="type", match=MatchValue(value=type_filter))]) if type_filter else None
        res = self.client.query_points(self.col, query=vector.tolist(), limit=k, query_filter=flt, with_payload=True)
        return [(p.payload, float(p.score)) for p in res.points]

    def get(self, unit_id):
        if not self._exists():
            return None
        r = self.client.retrieve(self.col, ids=[str(uuid.uuid5(_NS, unit_id))], with_payload=True)
        return r[0].payload if r else None

    def all_payloads(self):
        if not self._exists():
            return []
        out, offset = [], None
        while True:
            pts, offset = self.client.scroll(self.col, limit=256, offset=offset, with_payload=True)
            out.extend(p.payload for p in pts)
            if offset is None:
                return out

    def count(self):
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        if not self._exists():
            return {}
        return {t: self.client.count(self.col, count_filter=Filter(must=[FieldCondition(key="type", match=MatchValue(value=t))]),
                                     exact=True).count for t in ("text", "figure", "table")}


class MemoryStore(VectorStore):
    name = "memory"

    def __init__(self, s: Settings):
        super().__init__(s)
        self.dir = s.memory_index_dir
        self.payloads: list[dict[str, Any]] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        vp, pp = self.dir / "vectors.npy", self.dir / "payloads.jsonl"
        if vp.exists() and pp.exists():
            self.vectors = np.load(vp)
            self.payloads = [json.loads(line) for line in pp.read_text().splitlines() if line.strip()]

    def _save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        np.save(self.dir / "vectors.npy", self.vectors)
        (self.dir / "payloads.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in self.payloads))

    def reset(self, dim):
        self.payloads, self.vectors = [], np.zeros((0, dim), dtype=np.float32)
        self._save()

    def _write(self, payloads, vectors):
        ids = {p["unit_id"]: i for i, p in enumerate(self.payloads)}
        for p, v in zip(payloads, vectors):
            v = v.astype(np.float32) / (np.linalg.norm(v) or 1.0)
            if p["unit_id"] in ids:
                i = ids[p["unit_id"]]
                self.payloads[i], self.vectors[i] = p, v
            else:
                self.payloads.append(p)
                self.vectors = np.vstack([self.vectors, v[None, :]]) if self.vectors.size else v[None, :]
        self._save()

    def search(self, vector, k, type_filter=None):
        if not self.payloads:
            return []
        q = vector / (np.linalg.norm(vector) or 1.0)
        scores = self.vectors @ q
        idx = [i for i in np.argsort(-scores) if not type_filter or self.payloads[i]["type"] == type_filter][:k]
        return [(self.payloads[i], float(scores[i])) for i in idx]

    def get(self, unit_id):
        return next((p for p in self.payloads if p["unit_id"] == unit_id), None)

    def all_payloads(self):
        return list(self.payloads)

    def count(self):
        out = {"text": 0, "figure": 0, "table": 0}
        for p in self.payloads:
            out[p["type"]] += 1
        return out


_store: Optional[VectorStore] = None
_store_lock = threading.Lock()


def get_store(s: Settings, fresh: bool = False) -> VectorStore:
    global _store
    with _store_lock:
        if _store is None or fresh:
            if s.vector_backend == "memory":
                _store = MemoryStore(s)
            elif s.vector_backend in ("qdrant", "qdrant-local"):
                _store = QdrantStore(s, local=s.vector_backend == "qdrant-local")
            else:
                raise ConfigError(f"unknown VECTOR_BACKEND {s.vector_backend}")
        return _store
