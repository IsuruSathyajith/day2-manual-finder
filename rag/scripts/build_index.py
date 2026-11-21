"""Run the indexing pipeline: ingest > enrich > embed > upsert, then write data/index_report.json.

  python -m scripts.build_index                                   # default corpora
  python -m scripts.build_index --corpora enginuity               # just Tier A
  python -m scripts.build_index --dry-run                         # route + enrich from cache only, no embedding

Default corpora: Enginuity Task 2 (figures, tables, 60 gold questions), the ViDoRe checklists (text gold) and
Enginuity data-7.pdf (routing / OCR-gate practice on a real TM).
"""
from __future__ import annotations

import argparse
import json
import logging

from app.config import get_settings
from app.openrouter import CallLedger
from app.pipeline import build_index

DEFAULT = "enginuity,vidore,pdf:enginuity/task-1-component-identification/pdfs/data-7.pdf"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default=DEFAULT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    s = get_settings()
    ledger = CallLedger(s.cache_dir / "call_ledger.json", s.daily_call_cap)
    before = ledger.used_today()
    rep = build_index([c.strip() for c in args.corpora.split(",") if c.strip()], s, dry_run=args.dry_run)
    print(json.dumps({k: rep.get(k) for k in ("embed_model", "dimensions", "figure_embedding", "units_ingested",
                                              "units_after_enrich", "units_indexed", "rejected_count", "ocr_engine",
                                              "ocr_failed_pages", "enrichment", "timings", "model_calls")
                      if k in rep}, indent=2))
    for r in rep.get("routing", []):
        print(f"routing {r['document']}: {r['pages']} pages {r['classes']} regions={r['regions']} "
              f"ocr_pages={r['ocr_pages']} ocr_failed={r['ocr_failed']}")
    rej = rep.get("rejected", [])
    if rej:
        print(f"\nRejected units ({len(rej)}), first 15:")
        for r in rej[:15]:
            print(f"  {r['unit_id']} [{r['stage']}] {r['reason']}")
    print(f"\nModel calls used by this build: {ledger.used_today() - before} (today {ledger.used_today()}/{s.daily_call_cap})")


if __name__ == "__main__":
    main()
