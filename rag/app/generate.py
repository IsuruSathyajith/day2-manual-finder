"""Stage 6: answer with the artefact. Drop unsourced hits, let the top sourced hit decide the modality,
return the real figure / exact table rows / text span with its citation, or abstain and say why."""
from __future__ import annotations

import re
import time
from typing import Optional

from .config import Settings
from .openrouter import ModelError, OpenRouterClient
from .retrieve import Hit
from .schemas import Artefact, QueryResponse, Source

SYSTEM = (
    "You are a maintenance assistant for field engineers. Answer ONLY from the numbered sources provided. "
    "Cite sources inline as [S1], [S2]. Keep the answer under 80 words and practical. "
    "If the sources do not contain what is needed to answer, reply exactly: INSUFFICIENT: <one-line reason>."
)

STOP = set("the a an of to and or for in on with is are do does i my me this that these those be it what which "
           "need needs from as at by can should shown diagram figure table list parts part".split())


def _snippet(p: dict, n: int = 220) -> str:
    return re.sub(r"\s+", " ", p.get("search_text", ""))[:n]


def artefact_url(unit_id: str) -> str:
    return f"/artefact/{unit_id}"


def build_sources(hits: list[Hit], cited: Optional[str]) -> list[Source]:
    out = []
    for h in hits:
        p = h.payload
        has_img = h.type == "figure" or bool((p.get("artefact") or {}).get("image_path"))
        out.append(Source(rank=h.rank, unit_id=h.unit_id, type=h.type, score=round(h.score, 4), document=p.get("document", ""),
                          page=p.get("page"), citation=h.citation, sourced=h.sourced, cited=h.unit_id == cited,
                          snippet=_snippet(p), artefact_url=artefact_url(h.unit_id) if has_img else None))
    return out


def lexical_rows(question: str, columns: list[str], rows: list[list[str]], top: int = 5) -> list[int]:
    q = {t for t in re.findall(r"[a-z0-9][a-z0-9\-/]+", question.lower()) if t not in STOP}
    scored = []
    for i, r in enumerate(rows):
        toks = set(re.findall(r"[a-z0-9][a-z0-9\-/]+", " ".join(r).lower()))
        s = len(q & toks)
        if s:
            scored.append((s, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return sorted(i for _, i in scored[:top])


def _context(hits: list[Hit], n: int = 3, chars: int = 1800) -> str:
    blocks = []
    for i, h in enumerate(hits[:n], start=1):
        blocks.append(f"[S{i}] {h.citation} (type: {h.type})\n{h.payload.get('search_text', '')[:chars]}")
    return "\n\n".join(blocks)


def _table_block(columns: list[str], rows: list[list[str]], limit: int = 120) -> str:
    lines = ["Columns: " + " | ".join(columns)]
    for i, r in enumerate(rows[:limit], start=1):
        lines.append(f"R{i}: " + "; ".join(f"{c}={v}" for c, v in zip(columns, r) if v))
    return "\n".join(lines)


def answer(question: str, hits: list[Hit], s: Settings, client: Optional[OpenRouterClient], generate: bool = True,
           timings: Optional[dict] = None) -> QueryResponse:
    timings = timings if timings is not None else {}
    sourced = [h for h in hits if h.sourced]
    dropped = len(hits) - len(sourced)
    if not sourced:
        why = ("nothing was retrieved" if not hits else
               f"all {dropped} retrieved unit(s) lacked a resolvable document > page > unit id, so none can be cited")
        return QueryResponse(question=question, status="abstained", answer=f"I can't give a sourced answer: {why}.",
                             abstain_reason=why, sources=build_sources(hits, None), timings_ms=timings)
    top = sourced[0]
    if s.min_score and top.vector_score < s.min_score:
        why = (f"the best match scored {top.vector_score:.3f}, below MIN_SCORE={s.min_score}; "
               "nothing in the manuals looks relevant enough to cite")
        return QueryResponse(question=question, status="abstained", answer=f"I can't give a sourced answer: {why}.",
                             abstain_reason=why, sources=build_sources(hits, None), timings_ms=timings)

    p = top.payload
    art = p.get("artefact") or {}
    a = Artefact(type=top.type, unit_id=top.unit_id)  # type: ignore[arg-type]
    if top.type == "figure":
        a.url = artefact_url(top.unit_id)
    elif top.type == "table":
        a.columns, a.rows = art.get("columns", []), art.get("rows", [])
        a.image_url = f"{artefact_url(top.unit_id)}?format=image" if art.get("image_path") else None
        a.highlight_rows = lexical_rows(question, a.columns or [], a.rows or [])
    else:
        a.text = art.get("text", p.get("search_text", ""))
    resp = QueryResponse(question=question, status="retrieval_only", answer="", answer_type=top.type,  # type: ignore[arg-type]
                         artefact=a, citation=top.citation, sources=build_sources(hits, top.unit_id), timings_ms=timings)
    if not generate or client is None:
        return resp

    # sources for the model: the primary artefact is S1, followed by the next sourced hits
    ordered = [top] + [h for h in sourced[1:3]]
    ctx = _context(ordered)
    t0 = time.perf_counter()
    try:
        if top.type == "figure":
            model = s.figure_model
            prompt = (f"{SYSTEM}\n\nThe attached image is source [S1], the figure itself.\n\nSources:\n{ctx}\n\n"
                      f"Question: {question}\nAnswer:")
            res = client.vision(model, prompt, [s.data_dir / art["image_path"]], kind="generate", max_tokens=700)
        elif top.type == "table":
            model = s.text_model
            prompt = (f"Source [S1] is this table (rows numbered R1..Rn):\n{_table_block(a.columns or [], a.rows or [])}\n\n"
                      f"Other sources:\n{_context(ordered[1:], n=2)}\n\nQuestion: {question}\n"
                      "Answer, then on a final line write ROWS: <comma-separated row numbers you used, e.g. 3, 7>.")
            res = client.chat(model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                              kind="generate", max_tokens=700)
        else:
            model = s.text_model
            prompt = f"Sources:\n{ctx}\n\nQuestion: {question}\nAnswer:"
            res = client.chat(model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                              kind="generate", max_tokens=700)
    except ModelError as e:
        resp.timings_ms["generation"] = round((time.perf_counter() - t0) * 1000, 1)
        resp.status = "generation_failed"
        resp.answer = ("The answer model is unavailable right now, so here is the top sourced artefact without a "
                       "written answer. Check it yourself before acting.")
        resp.error = e.to_dict()
        return resp
    resp.timings_ms["generation"] = round((time.perf_counter() - t0) * 1000, 1)
    resp.models = {"generation": model}
    text = res.text.strip()
    if top.type == "table":
        m = re.search(r"ROWS:\s*([R\d,\s]+)\s*$", text)
        if m:
            nums = [int(x) - 1 for x in re.findall(r"\d+", m.group(1))]
            valid = [n for n in nums if 0 <= n < len(a.rows or [])]
            if valid:
                a.highlight_rows = sorted(set(valid))
            text = text[: m.start()].strip()
    if text.upper().startswith("INSUFFICIENT"):
        why = text.split(":", 1)[1].strip() if ":" in text else "the retrieved sources do not answer the question"
        resp.status = "abstained"
        resp.abstain_reason = f"the retrieved sources do not answer this: {why}"
        resp.answer = f"I can't answer this from the manuals: {why}"
        resp.artefact, resp.citation = None, None  # fail closed: nothing is presented as a sourced answer
        for src in resp.sources:
            src.cited = False
        return resp
    resp.status = "answered"
    resp.answer = text
    return resp
