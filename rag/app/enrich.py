"""Stage 3: make figures and tables retrievable without discarding the artefact.

- figures: search-oriented vision caption (cached by image hash, reasoning off, one call per figure),
  or the PDF's own printed figure title when the caption budget is spent
- tables: linearised column=value rows + caption + nearby heading for SEARCH; structured cells stay the ARTEFACT
- anything that cannot be made retrievable is rejected with a reason (never reaches the index)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .config import Settings
from .openrouter import BudgetExceeded, ModelError, OpenRouterClient
from .schemas import Rejection, Unit

CAPTION_PROMPT_VERSION = "v2"
CAPTION_PROMPT = """You are indexing a page from a military equipment technical manual so that maintenance engineers can find it with a text search.
Look at the image and output EXACTLY these six lines, nothing else:
TITLE: <the figure title exactly as printed, e.g. "Figure 17. Oil Filter Assembly and Sampling Valve"; if none, a short name>
DOCUMENT: <the manual number printed on the page, e.g. TM 9-2320-360-24P, or unknown>
PAGE: <the printed page number, e.g. 2-42, or unknown>
SYSTEM: <the system, assembly or component shown>
LABELS: <every visible text label, callout number and part number, comma-separated>
DESCRIPTION: <about 100 words: the main components and how they fit together, notable hardware (bolts, washers, gaskets, seals, O-rings, brackets, hoses), and what a maintainer would use this diagram for>"""

GENERIC_CAPTION = re.compile(r"^\s*(this is |an? |the )?(technical |engineering )?(diagram|drawing|image|figure|illustration)\b[^.]{0,40}\.?\s*$", re.I)


def parse_caption(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key in ("TITLE", "DOCUMENT", "PAGE", "SYSTEM", "LABELS", "DESCRIPTION"):
        m = re.search(rf"^\s*\**{key}\**\s*:\s*(.+?)(?=^\s*\**(TITLE|DOCUMENT|PAGE|SYSTEM|LABELS|DESCRIPTION)\**\s*:|\Z)",
                      text, flags=re.M | re.S)
        if m:
            out[key.lower()] = re.sub(r"\s+", " ", m.group(1)).strip()
    return out


def caption_is_usable(caption: str) -> tuple[bool, str]:
    words = re.findall(r"[A-Za-z]{2,}", caption)
    if not caption.strip():
        return False, "empty caption (reasoning may have used the token budget)"
    if len(words) < 15:
        return False, f"caption too short to retrieve on ({len(words)} words)"
    if GENERIC_CAPTION.match(caption.strip()):
        return False, "generic caption"
    return True, ""


def figure_search_text(parsed: dict[str, str], pdf_caption: Optional[str] = None) -> str:
    parts = []
    if parsed.get("title"):
        parts.append(f"Figure: {parsed['title']}")
    elif pdf_caption:
        parts.append(f"Figure: {pdf_caption}")
    if parsed.get("system"):
        parts.append(f"System: {parsed['system']}")
    if parsed.get("document") and parsed["document"].lower() != "unknown":
        parts.append(f"Manual: {parsed['document']}")
    if parsed.get("description"):
        parts.append(parsed["description"])
    if parsed.get("labels"):
        parts.append(f"Labels: {parsed['labels'][:600]}")
    return "\n".join(parts)


def linearise_table(columns: list[str], rows: list[list[str]], caption: str = "", heading: str = "",
                    max_chars: int = 6000) -> str:
    """Searchable copy only: caption + heading + column=value rows. Whitespace noise normalised."""
    norm = lambda s: re.sub(r"\s+", " ", str(s or "")).strip()  # noqa: E731
    cols = [norm(c) or f"col{i + 1}" for i, c in enumerate(columns)]
    head = []
    if caption:
        head.append(f"Table: {norm(caption)}")
    if heading:
        head.append(f"Section: {norm(heading)}")
    head.append("Columns: " + " | ".join(cols))
    lines = []
    for r in rows:
        pairs = [f"{c}={norm(v)}" for c, v in zip(cols, r) if norm(v)]
        if pairs:
            lines.append("; ".join(pairs))
    text = "\n".join(head + lines)
    return text[:max_chars]


def raw_table_text(rows: list[list[str]]) -> str:
    """Failure-mode reproduction: the table flattened to one string, no header, caption or heading."""
    return " ".join(str(c) for r in rows for c in r if c)


class Enricher:
    def __init__(self, s: Settings, client: Optional[OpenRouterClient]):
        self.s = s
        self.client = client
        self.rejected: list[Rejection] = []
        self.stats = {"captions_cached": 0, "captions_new": 0, "captions_pdf_text": 0, "pdf_caption_calls": 0}

    def reject(self, u: Unit, reason: str) -> None:
        self.rejected.append(Rejection(unit_id=u.unit_id or "?", stage="enrich", reason=reason))

    def run(self, units: list[Unit]) -> list[Unit]:
        kept: list[Unit] = []
        figures = {u.unit_id: u for u in units if u.type == "figure"}
        self._pairs: dict[str, list[Unit]] = {}
        for u in units:
            if u.type == "table" and u.meta.get("pairs_with"):
                self._pairs.setdefault(u.meta["pairs_with"], []).append(u)
        # figures first, so tables can borrow their paired figure's title as the nearby heading
        for u in units:
            if not u.provenance.is_sourced():
                self.reject(u, "no resolvable provenance (document > page > unit id)")
                continue
            if u.type == "figure":
                if self._figure(u):
                    kept.append(u)
        for u in units:
            if not u.provenance.is_sourced():
                continue
            if u.type == "table":
                pair = figures.get(u.meta.get("pairs_with", ""))
                if self._table(u, pair):
                    kept.append(u)
            elif u.type == "text":
                u.search_text = re.sub(r"[ \t]+", " ", u.artefact.get("text", "")).strip()
                if len(u.search_text) < 40:
                    self.reject(u, "text chunk too short")
                    continue
                kept.append(u)
        return kept

    # ----------------------------------------------------------- figures
    def _figure(self, u: Unit) -> bool:
        img = self.s.data_dir / u.artefact["image_path"]
        pdf_caption = u.meta.get("pdf_caption")
        is_pdf = bool(u.meta.get("figure_source"))
        if self.s.figure_text_mode == "title_only":
            # Failure-mode reproduction: no caption, only whatever title text the source carries.
            u.search_text = f"Figure: {pdf_caption}" if pdf_caption else f"Figure image {Path(u.artefact['image_path']).name}"
            u.artefact["caption_source"] = "title_only"
            return True
        want_vision = not is_pdf or self.stats["pdf_caption_calls"] < self.s.max_pdf_captions
        if want_vision and self.client is not None:
            try:
                res = self.client.caption(img, CAPTION_PROMPT, CAPTION_PROMPT_VERSION)
                if not res.get("cached") and is_pdf:
                    self.stats["pdf_caption_calls"] += 1
                self.stats["captions_cached" if res.get("cached") else "captions_new"] += 1
                parsed = parse_caption(res["caption"])
                text = figure_search_text(parsed, pdf_caption) if parsed else res["caption"]
                ok, why = caption_is_usable(parsed.get("description", text))
                if ok:
                    u.search_text = text
                    u.artefact["caption"] = parsed.get("description", res["caption"])
                    u.artefact["caption_source"] = f"vision:{res['model']}"
                    u.meta.update({"title": parsed.get("title"), "tm": parsed.get("document"),
                                   "page_label": parsed.get("page"), "system": parsed.get("system")})
                    if self.s.figure_parts_terms:
                        legend = self._parts_legend(u)
                        if legend:
                            u.search_text += "\nParts shown (callout = description): " + legend
                            u.meta["parts_terms"] = True
                    return True
                if not pdf_caption:
                    self.reject(u, why)
                    return False
            except BudgetExceeded as e:
                if not pdf_caption:
                    self.reject(u, f"caption skipped: {e}")
                    return False
            except ModelError as e:
                if not pdf_caption:
                    self.reject(u, f"captioning failed: {e}")
                    return False
        if pdf_caption:
            u.search_text = f"Figure: {pdf_caption}"
            u.artefact["caption_source"] = "pdf_text"
            u.meta["title"] = pdf_caption
            self.stats["captions_pdf_text"] += 1
            return True
        why = ("vision captioning unavailable (no API client / dry run)" if self.client is None else
               "vision caption not run: MAX_PDF_CAPTIONS budget spent")
        self.reject(u, f"no usable caption (no printed figure title; {why})")
        return False

    def _parts_legend(self, u: Unit, max_chars: int = 1500) -> str:
        """Fix for 'figure not retrievable by part name': the caption's labels are bare callout numbers, so map
        each callout to its description from the figure's own parts list (the table printed with the figure)."""
        items = []
        for t in self._pairs.get(u.unit_id, []):
            cols = [c.lower() for c in t.artefact.get("columns", [])]
            di = next((i for i, c in enumerate(cols) if "desc" in c), None)
            ii = next((i for i, c in enumerate(cols) if "item" in c), 0)
            if di is None:
                continue
            for r in t.artefact.get("rows", []):
                if di < len(r) and r[di]:
                    items.append(f"{r[ii] if ii < len(r) else ''} {r[di]}".strip())
        return "; ".join(dict.fromkeys(items))[:max_chars]

    # ------------------------------------------------------------ tables
    def _table(self, u: Unit, pair: Optional[Unit]) -> bool:
        cols, rows = u.artefact.get("columns") or [], u.artefact.get("rows") or []
        if not rows:
            self.reject(u, "table has no rows")
            return False
        if self.s.table_text_mode == "raw":
            u.search_text = raw_table_text(rows)
            return bool(u.search_text)
        caption = u.meta.get("pdf_caption") or ""
        heading = u.meta.get("heading") or ""
        if pair is not None and pair.meta.get("title"):
            tm = pair.meta.get("tm")
            caption = caption or f"Parts list for {pair.meta['title']}" + (f" ({tm})" if tm and tm != "unknown" else "")
            if pair.meta.get("system"):
                heading = heading or pair.meta["system"]
        u.search_text = linearise_table(cols, rows, caption, heading)
        u.meta["caption"] = caption
        return True
