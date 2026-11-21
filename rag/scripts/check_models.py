"""Confirm each configured model slug is live (template T1).

  python -m scripts.check_models            # listing check (free, no quota) + one tiny call per role
  python -m scripts.check_models --listing  # listing check only: zero model calls
"""
from __future__ import annotations

import argparse
import sys

from app.config import ConfigError, get_settings
from app.diagnostics import listing_check, run_model_check, t1_markdown
from app.openrouter import CallLedger, get_client


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listing", action="store_true", help="only check the public listings (no model calls)")
    ap.add_argument("--roles", default=None, help="comma list: embeddings,vision,text,figure,judge")
    args = ap.parse_args()
    s = get_settings()

    probs = s.problems()
    for p in probs:
        print(f"CONFIG PROBLEM: {p}")
    print("\nPublic listing check (no key, no quota):")
    for r in listing_check(s):
        print(f"  {'OK  ' if r.get('ok') else 'FAIL'} {r['role']:10s} {r.get('slug', '')}  {r.get('error', '')}")
    if args.listing:
        return
    try:
        s.require_key()
    except ConfigError as e:
        sys.exit(f"\nSTOP: {e}")
    if probs:
        sys.exit("\nSTOP: fix the configuration problems above first.")
    ledger = CallLedger(s.cache_dir / "call_ledger.json", s.daily_call_cap)
    print(f"\nTiny call per role (calls used today: {ledger.used_today()}/{s.daily_call_cap}):")
    rows = run_model_check(s, get_client(), args.roles.split(",") if args.roles else None)
    for r in rows:
        print(f"  {'OK  ' if r.get('ok') else 'FAIL'} {r['role']:10s} {r['slug']}  {r.get('ms', '')} ms  "
              f"{r.get('error') or r.get('note') or r.get('detail', '')}")
    print("\nT1 Model readiness log:\n")
    print(t1_markdown(rows))
    print(f"\nSaved to {s.model_check_path}. Calls used today: {ledger.used_today()}/{s.daily_call_cap}")
    if not all(r.get("ok") for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
