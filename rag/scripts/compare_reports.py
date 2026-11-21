"""Before/after comparison of two Layer A reports: per-type deltas and the question IDs that moved.

  python -m scripts.compare_reports data/reports/<before>.json data/reports/<after>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    print(f"before: {a['label']}  ->  after: {b['label']}\n")
    print("| Type | n | R@1 | R@3 | R@5 | MRR |\n|---|---|---|---|---|---|")
    for t in sorted(set(a["layer_a"]["by_type"]) | set(b["layer_a"]["by_type"])):
        x, y = a["layer_a"]["by_type"].get(t, {}), b["layer_a"]["by_type"].get(t, {})
        f = lambda k: f"{x.get(k, 0):.3f} → {y.get(k, 0):.3f}"  # noqa: E731
        print(f"| {t} | {y.get('n', x.get('n'))} | {f('recall@1')} | {f('recall@3')} | {f('recall@5')} | {f('mrr')} |")
    ka = {(r["qid"], r["type"]): r for r in a["layer_a"]["per_question"]}
    kb = {(r["qid"], r["type"]): r for r in b["layer_a"]["per_question"]}
    gained = [k for k in kb if k in ka and kb[k]["hit@5"] and not ka[k]["hit@5"]]
    lost = [k for k in kb if k in ka and not kb[k]["hit@5"] and ka[k]["hit@5"]]
    better = [k for k in kb if k in ka and (kb[k]["first_rank"] or 99) < (ka[k]["first_rank"] or 99)]
    worse = [k for k in kb if k in ka and (kb[k]["first_rank"] or 99) > (ka[k]["first_rank"] or 99)]
    print(f"\nEntered top-5 ({len(gained)}): {', '.join(f'{q}[{t}]' for q, t in gained)}")
    print(f"Left top-5 ({len(lost)}): {', '.join(f'{q}[{t}]' for q, t in lost)}")
    print(f"Rank improved: {len(better)}   Rank worsened: {len(worse)}")


if __name__ == "__main__":
    main()
