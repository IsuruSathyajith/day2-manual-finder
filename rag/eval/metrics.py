"""Layer A/B metric helpers: recall@k (hit-rate), MRR, precision@k, citation checks."""
from __future__ import annotations

import math
import re
from statistics import median
from typing import Any, Callable, Iterable

Hit = dict[str, Any]  # {"unit_id", "type", "document", "page", "rank", ...}


def is_relevant_fn(g: dict[str, Any], target: str) -> Callable[[Hit], bool]:
    """Relevance by provenance. Enginuity: unit-level gold. ViDoRe: page-level gold (document + page)."""
    if g["match"] == "unit":
        ids = set(g["gold"].get(target, []))
        return lambda h: h["unit_id"] in ids
    pages = {(p["document"], p["page"]) for p in g["gold_pages"]}
    return lambda h: (h["document"], h["page"]) in pages


def targets_for(g: dict[str, Any]) -> list[str]:
    """Enginuity questions have two retrieval targets (its figure and its table); ViDoRe has its content type."""
    if g["match"] == "unit":
        return [t for t in ("figure", "table") if g["gold"].get(t)]
    return [g["qtype"]]


def first_rank(hits: list[Hit], rel: Callable[[Hit], bool]) -> int | None:
    for h in hits:
        if rel(h):
            return int(h["rank"])
    return None


def per_question(g: dict[str, Any], hits: list[Hit], ks: Iterable[int] = (1, 3, 5)) -> list[dict[str, Any]]:
    rows = []
    for t in targets_for(g):
        rel = is_relevant_fn(g, t)
        r = first_rank(hits, rel)
        row = {"qid": g["qid"], "corpus": g["corpus"], "type": t, "category": g.get("category", ""), "first_rank": r,
               "rr": 1.0 / r if r else 0.0, "top5": [h["unit_id"] for h in hits[:5]]}
        for k in ks:
            row[f"hit@{k}"] = int(r is not None and r <= k)
            row[f"p@{k}"] = sum(1 for h in hits[:k] if rel(h)) / k
        if g["match"] == "unit":
            gold = g["gold"][t]
            row["unit_recall@5"] = len({h["unit_id"] for h in hits[:5]} & set(gold)) / len(gold)
        rows.append(row)
    return rows


def aggregate(rows: list[dict[str, Any]], key: str = "type", ks: Iterable[int] = (1, 3, 5)) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    out = {}
    for name, rs in sorted(groups.items()):
        n = len(rs)
        agg = {"n": n, "mrr": round(sum(r["rr"] for r in rs) / n, 3)}
        for k in ks:
            agg[f"recall@{k}"] = round(sum(r[f"hit@{k}"] for r in rs) / n, 3)
        agg["precision@5"] = round(sum(r["p@5"] for r in rs) / n, 3)
        out[name] = agg
    return out


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (k - lo), 1)


def p50(xs: list[float]) -> float | None:
    return round(median(xs), 1) if xs else None


def token_f1(a: str, b: str) -> float:
    ta = re.findall(r"[a-z0-9]+", a.lower())
    tb = re.findall(r"[a-z0-9]+", b.lower())
    if not ta or not tb:
        return 0.0
    common: dict[str, int] = {}
    for t in ta:
        if t in tb:
            common[t] = min(ta.count(t), tb.count(t))
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(ta), same / len(tb)
    return round(2 * prec * rec / (prec + rec), 3)


def polarity(text: str) -> str | None:
    t = text.strip().lower()
    if re.match(r"^(yes|yes,|typically yes|generally yes)", t):
        return "yes"
    if re.match(r"^(no|no,|not usually|these do not|they do not|it does not|most suppliers do not)", t):
        return "no"
    return None


def cited_correct(g: dict[str, Any], unit_id: str | None, document: str | None, page: int | None) -> bool:
    if not unit_id:
        return False
    if g["match"] == "unit":
        return unit_id in set(g["gold"].get("figure", [])) | set(g["gold"].get("table", []))
    return (document, page) in {(p["document"], p["page"]) for p in g["gold_pages"]}
