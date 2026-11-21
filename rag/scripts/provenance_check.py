"""Provenance evidence (E2.3, E4.2):
  1. spot-check N random indexed units: does each resolve to a document, a page and an artefact on disk?
  2. show the write-time fence: a deliberately broken unit (no page) is refused by the store.
  3. show the model-mismatch fence: a different EMBED_MODEL refuses to query.

  python -m scripts.provenance_check --n 5
"""
from __future__ import annotations

import argparse
import dataclasses
import random

import numpy as np

from app.config import get_settings
from app.retrieve import IndexMismatch, check_index, citation_for
from app.schemas import Provenance, Unit
from app.store import MemoryStore, get_store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    s = get_settings()
    store = get_store(s)
    payloads = store.all_payloads()
    rnd = random.Random(args.seed)
    by_type: dict[str, list] = {}
    for p in payloads:
        by_type.setdefault(p["type"], []).append(p)
    picks = []
    while len(picks) < min(args.n, len(payloads)):
        for t in ("figure", "table", "text"):
            if by_type.get(t) and len(picks) < args.n:
                picks.append(rnd.choice(by_type[t]))
    print(f"1) Spot-check of {len(picks)} indexed units\n")
    print("| unit | type | citation | artefact on disk | search text starts |\n|---|---|---|---|---|")
    for p in picks:
        art = p.get("artefact") or {}
        path = art.get("image_path")
        on_disk = (s.data_dir / path).is_file() if path else ("text span" if p["type"] == "text" else "rows in payload")
        print(f"| {p['unit_id']} | {p['type']} | {citation_for(p)} | {on_disk} | {p['search_text'][:70]!r} |")

    print("\n2) Write-time fence: upserting a unit with no page into a scratch in-memory store")
    scratch = MemoryStore(dataclasses.replace(s, data_dir=s.cache_dir / "scratch_store"))
    scratch.reset(4)
    bad = Unit(type="figure", search_text="a wiring diagram", artefact={},
               provenance=Provenance(document="TM-X", page=None, unit_id="broken-1"))
    good = Unit(type="text", search_text="valid text", artefact={"text": "valid text"},
                provenance=Provenance(document="TM-X", page=3, unit_id="ok-1"))
    n, rej = scratch.upsert([bad, good], np.eye(2, 4, dtype=np.float32), "test")
    print(f"   written={n}; rejected={[r.model_dump() for r in rej]}")

    print("\n3) Model-mismatch fence: pretending EMBED_MODEL changed")
    try:
        other = next(m for m in ("nvidia/nemotron-3.5-embed-1b:free", "nvidia/nemotron-3.5-embed-8b:free") if m != s.embed_model)
        check_index(dataclasses.replace(s, embed_model=other))
        print("   (no error: unexpected)")
    except IndexMismatch as e:
        print(f"   refused: {e}")


if __name__ == "__main__":
    main()
