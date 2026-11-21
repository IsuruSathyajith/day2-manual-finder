"""One command for Layers A, B and C. Saves a JSON + Markdown report with per-question results.

  python -m eval.run_eval --label baseline                 # Layer A only (cheap: 1-2 batched calls)
  python -m eval.run_eval --label final --layers A,B,C --sample 10
  python -m eval.run_eval --direct ...                     # in-process instead of via the API

Layer A runs with the generator out of the loop. Layer B calls the same /query endpoint the UI uses.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import get_settings
from app.openrouter import CallLedger, ModelError, get_client
from eval.metrics import aggregate, cited_correct, p50, per_question, percentile, polarity, token_f1

JUDGE_PROMPT = """You are grading a maintenance assistant. Temperature 0. Be strict but fair.
Question: {question}
Reference answer: {gold}
Assistant answer: {answer}
Sources the assistant was given (its evidence):
{sources}

Output exactly two lines:
CORRECT: yes | partial | no   (does the assistant answer agree with the reference on the key facts?)
FAITHFUL: yes | no            (is every claim in the assistant answer supported by the sources above?)"""


# --------------------------------------------------------------- backends
class ApiBackend:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.h = httpx.Client(timeout=600)

    def retrieve_batch(self, questions: list[str], k: int, alpha: Optional[float]) -> dict[str, Any]:
        r = self.h.post(f"{self.base}/retrieve_batch", json={"questions": questions, "k": k, "hybrid_alpha": alpha})
        _raise(r)
        return r.json()

    def query(self, question: str) -> dict[str, Any]:
        r = self.h.post(f"{self.base}/query", json={"question": question, "k": 5, "generate": True})
        if r.status_code >= 400:
            return {"status": "error", "error": r.json(), "timings_ms": {}, "calls": {}}
        return r.json()

    def artefact(self, unit_id: str) -> dict[str, Any]:
        r = self.h.get(f"{self.base}/artefact/{unit_id}", params={"format": "json"})
        return r.json() if r.status_code == 200 else {}


class DirectBackend:
    def __init__(self):
        from app.retrieve import Retriever
        from app.store import get_store

        self.s = get_settings()
        self.r = Retriever(self.s, get_store(self.s), get_client())

    def retrieve_batch(self, questions, k, alpha):
        from app.openrouter import track_calls

        t0 = time.perf_counter()
        with track_calls() as c:
            res = self.r.search_many(questions, k=k, alpha=alpha)
        return {"results": [[{"rank": h.rank, "unit_id": h.unit_id, "type": h.type, "score": h.score,
                              "document": h.payload.get("document"), "page": h.payload.get("page")} for h in hits]
                            for hits in res],
                "timings_ms": {"retrieval_total": (time.perf_counter() - t0) * 1000}, "calls": dict(c)}

    def query(self, question):
        from app.server import query
        from app.schemas import QueryRequest

        try:
            return query(QueryRequest(question=question, k=5)).model_dump()
        except Exception as e:
            return {"status": "error", "error": {"message": str(e)}, "timings_ms": {}, "calls": {}}

    def artefact(self, unit_id):
        p = self.r.store.get(unit_id) or {}
        return {"search_text": p.get("search_text", "")}


def _raise(r: httpx.Response) -> None:
    if r.status_code >= 400:
        try:
            body = r.json()
        except Exception:
            body = r.text
        sys.exit(f"API error {r.status_code}: {body}")


# ---------------------------------------------------------------- layers
def layer_a(gold: list[dict], backend, k: int, alpha: Optional[float]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = backend.retrieve_batch([g["question"] for g in gold], k, alpha)
    elapsed = (time.perf_counter() - t0) * 1000
    rows = []
    for g, hits in zip(gold, res["results"]):
        rows.extend(per_question(g, hits))
    eng = [r for r in rows if r["corpus"] == "enginuity"]
    return {
        "by_type": aggregate(rows, "type"),
        "by_corpus_type": {c: aggregate([r for r in rows if r["corpus"] == c], "type") for c in sorted({r["corpus"] for r in rows})},
        "by_category_enginuity": aggregate(eng, "category") if eng else {},
        "per_question": rows,
        "retrieval_ms_total": round(elapsed, 1),
        "retrieval_ms_per_question": round(elapsed / max(len(gold), 1), 1),
        "calls": res.get("calls", {}),
        "match_level": "Enginuity: unit-level (exact gold figure/table unit). ViDoRe: page-level (gold document+page, "
                       "the finest gold the dataset provides).",
    }


def judge(client, s, g: dict, resp: dict, sources_text: str) -> dict[str, Any]:
    prompt = JUDGE_PROMPT.format(question=g["question"], gold=g.get("answer", "")[:1200],
                                 answer=resp.get("answer", "")[:1500], sources=sources_text[:5000])
    try:
        r = client.chat(s.judge_model, [{"role": "user", "content": prompt}], kind="judge", max_tokens=300, temperature=0)
    except ModelError as e:
        return {"error": str(e)}
    c = re.search(r"CORRECT:\s*(yes|partial|no)", r.text, re.I)
    f = re.search(r"FAITHFUL:\s*(yes|no)", r.text, re.I)
    return {"correct": c.group(1).lower() if c else None, "faithful": f.group(1).lower() if f else None, "raw": r.text[:300]}


def layer_b(gold: list[dict], backend, use_judge: bool) -> dict[str, Any]:
    s = get_settings()
    client = get_client() if use_judge else None
    per = []
    for g in gold:
        resp = backend.query(g["question"])
        cited = next((x for x in resp.get("sources", []) if x.get("cited")), None)
        art = resp.get("artefact") or {}
        answered = resp.get("status") == "answered"
        row: dict[str, Any] = {
            "qid": g["qid"], "corpus": g["corpus"], "status": resp.get("status"), "answer": resp.get("answer", ""),
            "gold_answer": g.get("answer", ""), "cited_unit": cited and cited["unit_id"], "citation": resp.get("citation"),
            "answer_type": resp.get("answer_type"), "timings_ms": resp.get("timings_ms", {}), "calls": resp.get("calls", {}),
            "error": resp.get("error"),
        }
        row["citation_correct"] = bool(cited) and cited_correct(g, cited["unit_id"], cited.get("document"), cited.get("page"))
        row["wrong_source"] = answered and not row["citation_correct"]
        row["artefact_correct"] = bool(art) and cited_correct(g, art.get("unit_id"), cited and cited.get("document"),
                                                               cited and cited.get("page"))
        row["token_f1"] = token_f1(resp.get("answer", ""), g.get("answer", ""))
        pg, pa = polarity(g.get("answer", "")), polarity(resp.get("answer", ""))
        row["polarity_match"] = None if pg is None or pa is None else pg == pa
        if use_judge and answered:
            src_text = "\n\n".join(f"[{x['citation']}] {backend.artefact(x['unit_id']).get('search_text', '')[:1500]}"
                                   for x in resp.get("sources", [])[:3])
            row["judge"] = judge(client, s, g, resp, src_text)
        per.append(row)
        print(f"  {g['qid']}: {row['status']} cited={row['cited_unit']} correct_src={row['citation_correct']}"
              + (f" judge={row.get('judge', {}).get('correct')}" if use_judge else ""), flush=True)
    answered = [r for r in per if r["status"] == "answered"]
    judged = [r for r in answered if r.get("judge", {}).get("correct")]
    score = {"yes": 1.0, "partial": 0.5, "no": 0.0}
    pol = [r for r in per if r["polarity_match"] is not None]
    return {
        "n": len(per),
        "answered": len(answered),
        "abstained": sum(1 for r in per if r["status"] == "abstained"),
        "generation_failed": sum(1 for r in per if r["status"] in ("generation_failed", "error")),
        "answer_correctness_judge": round(sum(score[r["judge"]["correct"]] for r in judged) / len(judged), 3) if judged else None,
        "faithfulness_judge": round(sum(1 for r in judged if r["judge"].get("faithful") == "yes") / len(judged), 3) if judged else None,
        "judged_n": len(judged),
        "token_f1_mean": round(sum(r["token_f1"] for r in per) / len(per), 3) if per else None,
        "polarity_agreement": round(sum(1 for r in pol if r["polarity_match"]) / len(pol), 3) if pol else None,
        "polarity_n": len(pol),
        "citation_accuracy": round(sum(1 for r in per if r["citation_correct"]) / len(per), 3) if per else None,
        "wrong_source_rate": round(sum(1 for r in answered if r["wrong_source"]) / len(answered), 3) if answered else None,
        "artefact_correctness": round(sum(1 for r in per if r["artefact_correct"]) / len(per), 3) if per else None,
        "per_question": per,
    }


def layer_c(b: Optional[dict], a: Optional[dict], s) -> dict[str, Any]:
    rep = {}
    try:
        rep = json.loads(s.index_report_path.read_text())
    except Exception:
        pass
    out: dict[str, Any] = {
        "ingestion_time_s": (rep.get("timings") or {}).get("total_s"),
        "ingestion_breakdown_s": rep.get("timings"),
        "index_units": rep.get("units_indexed"),
        "vector_bytes_estimate": rep.get("vector_bytes_estimate"),
        "index_size_bytes_on_disk": rep.get("index_size_bytes"),
        "artefact_bytes": rep.get("artefact_bytes"),
        "ingestion_model_calls": rep.get("model_calls"),
    }
    if a:
        out["layer_a_retrieval_ms_per_question_batched"] = a["retrieval_ms_per_question"]
    if b and b["per_question"]:
        per = [r for r in b["per_question"] if r["timings_ms"]]
        ret = [r["timings_ms"].get("retrieval") for r in per if r["timings_ms"].get("retrieval") is not None]
        gen = [r["timings_ms"].get("generation") for r in per if r["timings_ms"].get("generation") is not None]
        tot = [r["timings_ms"].get("total") for r in per if r["timings_ms"].get("total") is not None]
        calls = [sum(r["calls"].values()) for r in per if r["calls"] is not None]
        cpq = sum(calls) / len(calls) if calls else None
        out.update({
            "latency_ms": {"retrieval_p50": p50(ret), "retrieval_p95": percentile(ret, 95),
                           "generation_p50": p50(gen), "generation_p95": percentile(gen, 95),
                           "total_p50": p50(tot), "total_p95": percentile(tot, 95)},
            "calls_per_query_mean": round(cpq, 2) if cpq is not None else None,
            "calls_note": "counts real requests incl. retries; query embeddings served from cache count 0",
            "queries_per_minute_under_cap": round(s.rpm_limit / max(cpq or 2, 1), 1),
            "queries_per_day_under_cap": int(s.daily_call_cap / max(cpq or 2, 1)) if s.daily_call_cap else None,
            "rate_limit_note": f"free tier: 20 req/min per model; client throttles to {s.rpm_limit}/min. "
                               f"Daily cap configured at {s.daily_call_cap} requests.",
        })
    return out


# ---------------------------------------------------------------- report
def to_markdown(rep: dict[str, Any]) -> str:
    L = [f"# Evaluation report: {rep['label']}", "", f"- run at: {rep['run_at']}", f"- index: {rep.get('index_info')}", ""]
    a = rep.get("layer_a")
    if a:
        L += ["## Layer A: retrieval by type (generator out of the loop)", "", a["match_level"], "",
              "| Type | n | Recall@1 | Recall@3 | Recall@5 | MRR | P@5 | Stage |", "|---|---|---|---|---|---|---|---|"]
        for t, m in a["by_type"].items():
            L.append(f"| {t} | {m['n']} | {m['recall@1']} | {m['recall@3']} | {m['recall@5']} | {m['mrr']} | {m['precision@5']} | {rep['label']} |")
        for c, by in a["by_corpus_type"].items():
            L += ["", f"**{c}**", "", "| Type | n | R@1 | R@3 | R@5 | MRR |", "|---|---|---|---|---|---|"]
            for t, m in by.items():
                L.append(f"| {t} | {m['n']} | {m['recall@1']} | {m['recall@3']} | {m['recall@5']} | {m['mrr']} |")
        if a.get("by_category_enginuity"):
            L += ["", "**Enginuity by question category** (figure+table targets pooled)", "", "| Category | n | R@5 | MRR |", "|---|---|---|---|"]
            for t, m in a["by_category_enginuity"].items():
                L.append(f"| {t} | {m['n']} | {m['recall@5']} | {m['mrr']} |")
        misses = [r for r in a["per_question"] if not r["hit@5"]]
        L += ["", f"Misses at k=5: {len(misses)}", ""]
        for r in misses[:40]:
            L.append(f"- {r['qid']} [{r['type']}] top5={r['top5']}")
    b = rep.get("layer_b")
    if b:
        L += ["", "## Layers B and C (template T4)", "", "| Layer | Metric | Value | How measured / sample size |", "|---|---|---|---|",
              f"| B | Answer correctness (LLM judge) | {b['answer_correctness_judge']} | judge `{rep['models']['judge']}`, temp 0, n={b['judged_n']} answered |",
              f"| B | Answer polarity agreement (yes/no) | {b['polarity_agreement']} | string rule, n={b['polarity_n']} |",
              f"| B | Token F1 vs reference | {b['token_f1_mean']} | n={b['n']} (undercounts long answers) |",
              f"| B | Faithfulness (judge) | {b['faithfulness_judge']} | judge vs top-3 sources, n={b['judged_n']}; plus manual five-answer check |",
              f"| B | Citation accuracy | {b['citation_accuracy']} | cited unit is gold (unit or page), n={b['n']} |",
              f"| B | Wrong-source rate | {b['wrong_source_rate']} | answered with a non-gold citation / answered ({b['answered']}) |",
              f"| B | Artefact correctness | {b['artefact_correctness']} | returned artefact is gold, n={b['n']} |",
              f"| B | Abstained / failed | {b['abstained']} / {b['generation_failed']} | of n={b['n']} |"]
    c = rep.get("layer_c")
    if c:
        lat = c.get("latency_ms", {})
        if not b:
            L += ["", "## Layer C", "", "| Layer | Metric | Value | How measured |", "|---|---|---|---|"]
        L += [f"| C | Latency p50 / p95 retrieval | {lat.get('retrieval_p50')} / {lat.get('retrieval_p95')} ms | per /query |",
              f"| C | Latency p50 / p95 generation | {lat.get('generation_p50')} / {lat.get('generation_p95')} ms | per /query |",
              f"| C | Calls per query | {c.get('calls_per_query_mean')} | {c.get('calls_note', '')} |",
              f"| C | Ingestion time and index size | {c.get('ingestion_time_s')} s; {c.get('vector_bytes_estimate')} B vectors; {c.get('artefact_bytes')} B artefacts | index_report.json |",
              f"| C | Queries per minute under the cap | {c.get('queries_per_minute_under_cap')} (≈{c.get('queries_per_day_under_cap')}/day) | {c.get('rate_limit_note', '')} |"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run")
    ap.add_argument("--layers", default="A")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--direct", action="store_true", help="run in-process instead of through the API")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--hybrid-alpha", type=float, default=None)
    ap.add_argument("--sample", type=int, default=10, help="Layer B sample size (free-tier budget)")
    ap.add_argument("--full", action="store_true", help="Layer B on every question")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--corpus", default=None, help="restrict to one corpus (enginuity|vidore)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--force", action="store_true", help="run even if the estimate exceeds today's remaining calls")
    args = ap.parse_args()

    s = get_settings()
    gold = json.loads((s.data_dir / "qa.json").read_text())
    if args.corpus:
        gold = [g for g in gold if g["corpus"] == args.corpus]
    layers = {x.strip().upper() for x in args.layers.split(",")}
    backend = DirectBackend() if args.direct else ApiBackend(args.api)

    # Layer B sample: stratified, fixed seed, so before/after runs use the same questions
    rnd = random.Random(args.seed)
    by_corpus: dict[str, list] = {}
    for g in gold:
        by_corpus.setdefault(g["corpus"], []).append(g)
    sample = gold if args.full else []
    if not args.full:
        per = max(1, args.sample // max(len(by_corpus), 1))
        for c, gs in sorted(by_corpus.items()):
            sample += rnd.sample(gs, min(per, len(gs)))
    ledger = CallLedger(s.cache_dir / "call_ledger.json", s.daily_call_cap)
    est = (math.ceil(len(gold) / s.embed_batch) if "A" in layers else 0) + \
          (len(sample) * (2 if not args.no_judge else 1) if "B" in layers else 0)
    remaining = s.daily_call_cap - ledger.used_today() if s.daily_call_cap else 10**9
    print(f"Questions: {len(gold)} | Layer B sample: {len(sample) if 'B' in layers else 0} | "
          f"estimated model calls ≤ {est} (cached embeddings cost 0) | remaining today: {remaining}")
    if est > remaining and not args.force:
        sys.exit("Estimate exceeds today's remaining free calls. Lower --sample, use --no-judge, or pass --force.")

    rep: dict[str, Any] = {"label": args.label, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "models": s.model_roles(), "settings": {"k": args.k, "hybrid_alpha": args.hybrid_alpha
                                                                    if args.hybrid_alpha is not None else s.hybrid_alpha,
                                                                    "figure_text_mode": s.figure_text_mode,
                                                                    "table_text_mode": s.table_text_mode}}
    try:
        idx = json.loads(s.index_report_path.read_text())
        rep["index_info"] = {k: idx.get(k) for k in ("embed_model", "dimensions", "built_at", "units_indexed",
                                                      "figure_text_mode", "table_text_mode", "figure_embedding")}
    except Exception:
        rep["index_info"] = None
    if "A" in layers:
        print("Layer A ...")
        rep["layer_a"] = layer_a(gold, backend, args.k, args.hybrid_alpha)
        for t, m in rep["layer_a"]["by_type"].items():
            print(f"  {t:7s} n={m['n']:3d} R@1={m['recall@1']:.3f} R@3={m['recall@3']:.3f} R@5={m['recall@5']:.3f} MRR={m['mrr']:.3f}")
    if "B" in layers:
        print(f"Layer B on {len(sample)} questions ...")
        rep["layer_b"] = layer_b(sample, backend, use_judge=not args.no_judge)
    if "C" in layers or "B" in layers:
        rep["layer_c"] = layer_c(rep.get("layer_b"), rep.get("layer_a"), s)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{re.sub(r'[^A-Za-z0-9_-]', '_', args.label)}"
    (s.reports_dir / f"{stem}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    (s.reports_dir / f"{stem}.md").write_text(to_markdown(rep))
    print(f"Saved {s.reports_dir / stem}.json and .md")


if __name__ == "__main__":
    main()
