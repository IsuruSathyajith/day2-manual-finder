"""Stage 1-2: loaders per corpus (one interface), content-type router, OCR gate, figure/table extraction.

Every Unit leaves this module stamped with document > page > unit id. Pages that fail the OCR gate are
sent to a review queue and never produce units.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from .config import Settings
from .schemas import Provenance, Unit

# ----------------------------------------------------------------- tuning
MIN_TEXT_CHARS = 50  # below this a page has "no text layer"
SCAN_IMAGE_COVER = 0.60  # a page-filling image
FIG_MIN_FRAC = 0.03  # figure must cover >= 3% of the page ...
FIG_MIN_SIDE = 72.0  # ... and be at least 1 inch on each side (drops icons / rules)
VECTOR_FIG_MIN_PATHS = 40
VECTOR_FIG_MIN_FRAC = 0.12
HEADER_BAND = 0.07
CHUNK_CHARS = 900
FIG_CAPTION_RE = re.compile(r"^\s*(fig(ure)?\.?)\s*[\dA-Z][\w\-\.]*", re.I)


# ----------------------------------------------------------------- OCR gate
def garbled_ratio(text: str) -> float:
    """Share of tokens that look like OCR noise (very short symbols, mostly non-alphanumeric, vowel-less words)."""
    toks = re.findall(r"\S+", text)
    if len(toks) < 5:
        return 1.0
    bad = 0
    for t in toks:
        core = t.strip(".,;:()[]{}\"'")
        if not core:
            bad += 1
            continue
        alnum = sum(ch.isalnum() for ch in core)
        if alnum / len(core) < 0.6:
            bad += 1
        elif len(core) == 1 and not core.isalnum():
            bad += 1
        elif core.isalpha() and len(core) >= 5 and not re.search(r"[aeiouyAEIOUY]", core):
            bad += 1
        elif re.search(r"(.)\1{3,}", core) and not core.isdigit():
            bad += 1
    return bad / len(toks)


@dataclass
class OcrResult:
    text: str
    engine: str
    confidence: Optional[float]
    garbled: float
    passed: bool
    reason: str = ""


def tesseract_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except Exception:
        return False
    return shutil.which("tesseract") is not None


def ocr_gate(text: str, confidence: Optional[float], engine: str, s: Settings) -> OcrResult:
    g = garbled_ratio(text)
    reasons = []
    if confidence is not None and confidence < s.ocr_min_conf:
        reasons.append(f"confidence {confidence:.0f} < {s.ocr_min_conf:.0f}")
    if g > s.ocr_max_garbled:
        reasons.append(f"garbled ratio {g:.2f} > {s.ocr_max_garbled:.2f}")
    return OcrResult(text=text, engine=engine, confidence=confidence, garbled=round(g, 3),
                     passed=not reasons, reason="; ".join(reasons))


# --------------------------------------------------------------- routing
@dataclass
class PageInfo:
    page: int
    cls: str  # native | mixed | scanned | scanned_text_layer | blank
    text_chars: int
    n_images: int
    image_cover: float
    n_drawings: int
    n_tables: int
    n_figures: int = 0
    ocr: Optional[dict[str, Any]] = None
    indexed: bool = True
    note: str = ""


@dataclass
class Region:
    kind: str  # text | figure | table
    page: int
    bbox: list[float]
    order: int
    text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutedDoc:
    doc_id: str
    path: str
    pages: list[PageInfo]
    regions: list[Region]
    review_queue: list[dict[str, Any]]

    def class_counts(self) -> dict[str, int]:
        return dict(Counter(p.cls for p in self.pages))


def _norm_hf(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text)).strip().lower()


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inside(inner, outer, tol: float = 2.0) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] - tol <= cx <= outer[2] + tol and outer[1] - tol <= cy <= outer[3] + tol


OcrFn = Callable[[Any, int], OcrResult]  # (pymupdf.Page, page_no) -> OcrResult


def route_pdf(path: Path, doc_id: str, s: Settings, ocr_fn: Optional[OcrFn] = None) -> RoutedDoc:
    """Classify every page and emit text / figure / table regions in reading order, with page numbers."""
    import pymupdf

    doc = pymupdf.open(path)
    pages: list[PageInfo] = []
    regions: list[Region] = []
    review: list[dict[str, Any]] = []

    # pass 1: find repeated header/footer lines (same normalised text in top/bottom band on many pages)
    band_counts: Counter = Counter()
    for page in doc:
        h = page.rect.height
        for b in page.get_text("blocks"):
            if b[6] != 0:
                continue
            if b[3] < h * HEADER_BAND or b[1] > h * (1 - HEADER_BAND):
                band_counts[_norm_hf(b[4])] += 1
    hf_threshold = max(3, int(0.25 * doc.page_count))
    header_footer = {t for t, n in band_counts.items() if n >= hf_threshold and t}

    for pno, page in enumerate(doc, start=1):
        W, H = page.rect.width, page.rect.height
        parea = W * H
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]
        text_chars = sum(len(re.sub(r"\s", "", b[4])) for b in blocks)
        imgs = []
        for info in page.get_image_info(xrefs=True):
            bb = list(pymupdf.Rect(info["bbox"]) & page.rect)
            if _area(bb) > 0:
                imgs.append({"bbox": bb, "xref": info.get("xref", 0)})
        image_cover = max([_area(i["bbox"]) / parea for i in imgs] or [0.0])
        drawings = page.get_drawings()
        try:
            tabs = [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]
        except Exception:
            tabs = []

        info = PageInfo(page=pno, cls="native", text_chars=text_chars, n_images=len(imgs),
                        image_cover=round(image_cover, 3), n_drawings=len(drawings), n_tables=len(tabs))

        # ---- classify
        if text_chars < MIN_TEXT_CHARS and image_cover >= SCAN_IMAGE_COVER:
            info.cls = "scanned"
        elif image_cover >= 0.85 and text_chars >= MIN_TEXT_CHARS:
            info.cls = "scanned_text_layer"  # watch-out: scans that carry an invisible OCR layer
        elif text_chars < 20 and not imgs and len(drawings) < 5:
            info.cls = "blank"

        if info.cls in ("scanned", "scanned_text_layer"):
            layer_text = "\n".join(b[4] for b in blocks)
            if info.cls == "scanned_text_layer":
                res = ocr_gate(layer_text, None, "embedded_text_layer", s)
            elif ocr_fn is None:
                res = OcrResult("", "none", None, 1.0, False, "no OCR engine available")
            else:
                res = ocr_fn(page, pno)
            info.ocr = {k: v for k, v in asdict(res).items() if k != "text"}
            if not res.passed:
                info.indexed = False
                info.note = f"OCR gate failed: {res.reason}"
                review.append({"document": doc_id, "page": pno, "engine": res.engine, "reason": res.reason,
                               "confidence": res.confidence, "garbled": res.garbled, "sample": res.text[:200]})
            else:
                chunks = _chunk_text([(res.text, False)])
                for i, c in enumerate(chunks):
                    regions.append(Region("text", pno, [0, 0, W, H], i, c, {"ocr": res.engine}))
            pages.append(info)
            continue
        if info.cls == "blank":
            info.indexed = False
            info.note = "blank page"
            pages.append(info)
            continue

        # ---- figure regions: raster images ...
        figs: list[dict[str, Any]] = []
        for im in imgs:
            bb = im["bbox"]
            if _area(bb) / parea >= FIG_MIN_FRAC and (bb[2] - bb[0]) >= FIG_MIN_SIDE and (bb[3] - bb[1]) >= FIG_MIN_SIDE:
                figs.append({"bbox": bb, "xref": im["xref"], "source": "raster"})
        # ... and vector drawings (wiring diagrams / exploded views are often vector), excluding table rules
        tab_boxes = [list(t.bbox) for t in tabs]
        paths = []
        for d in drawings:
            r = d.get("rect")
            if r is None or r.width < 2 and r.height < 2:
                continue
            rb = [r.x0, r.y0, r.x1, r.y1]
            if any(_inside(rb, tb) for tb in tab_boxes) or any(_inside(rb, f["bbox"]) for f in figs):
                continue
            if (r.width < 1.5 or r.height < 1.5) and max(r.width, r.height) > 0.5 * W:
                continue  # long thin rule (page border / separator)
            paths.append(rb)
        if len(paths) >= VECTOR_FIG_MIN_PATHS:
            ub = [min(p[0] for p in paths), min(p[1] for p in paths), max(p[2] for p in paths), max(p[3] for p in paths)]
            ub = list(pymupdf.Rect(ub) & page.rect)
            if _area(ub) / parea >= VECTOR_FIG_MIN_FRAC:
                figs.append({"bbox": ub, "xref": 0, "source": "vector"})
        info.n_figures = len(figs)

        # ---- text blocks (drop header/footer and callout labels inside figures/tables)
        kept = []
        captions = []
        for b in blocks:
            bb = list(b[:4])
            t = b[4].strip()
            if not t:
                continue
            if (bb[3] < H * HEADER_BAND or bb[1] > H * (1 - HEADER_BAND)) and _norm_hf(t) in header_footer:
                continue
            if FIG_CAPTION_RE.match(t):
                captions.append((bb, t))
            if any(_inside(bb, f["bbox"]) for f in figs) or any(_inside(bb, tb) for tb in tab_boxes):
                continue
            kept.append((bb, t))
        two_col = sum(1 for bb, _ in kept if bb[0] > 0.45 * W and (bb[2] - bb[0]) < 0.55 * W) >= max(2, 0.3 * len(kept))

        def order_key(item):
            bb = item[0]
            col = 1 if two_col and bb[0] > 0.45 * W else 0
            return (col, round(bb[1] / 4), bb[0])

        kept.sort(key=order_key)
        units_text = [(t, _looks_like_heading(t)) for _, t in kept]
        for i, c in enumerate(_chunk_text(units_text)):
            regions.append(Region("text", pno, [0, 0, W, H], i, c))

        for i, f in enumerate(figs):
            cap = _nearest_caption(f["bbox"], captions)
            regions.append(Region("figure", pno, [round(x, 1) for x in f["bbox"]], i, cap or "",
                                  {"xref": f["xref"], "source": f["source"], "pdf_caption": cap}))
        for i, t in enumerate(tabs):
            raw = t.extract()
            header = [h or f"col{j + 1}" for j, h in enumerate(t.header.names)] if t.header else [c or "" for c in raw[0]]
            body_raw = raw[1:] if t.header and t.header.external is False else raw
            body = explode_rows(body_raw)
            if any(len((c or "").split("\n")) >= 3 for row in body_raw for c in row):
                rebuilt = rows_from_words(page, t)
                if rebuilt and len(rebuilt) > len(body):
                    body = rebuilt
            cap = _nearest_caption(list(t.bbox), [(bb, tt) for bb, tt in kept if re.match(r"^\s*table", tt, re.I)])
            regions.append(Region("table", pno, [round(x, 1) for x in t.bbox], i, cap or "",
                                  {"columns": [str(h).replace("\n", " ").strip() for h in header], "rows": body,
                                   "pdf_caption": cap}))
        if figs or tabs:
            info.cls = "mixed" if text_chars >= MIN_TEXT_CHARS else info.cls
        pages.append(info)
    return RoutedDoc(doc_id=doc_id, path=str(path), pages=pages, regions=regions, review_queue=review)


def _clean_cell(c: str) -> str:
    c = re.sub(r"(\s?\.){3,}", " ", c)  # dot leaders
    c = re.sub(r"--", "-", c)  # TM typesetting doubles hyphens in stock numbers
    return re.sub(r"\s+", " ", c).strip()


def explode_rows(rows: list[list[Optional[str]]]) -> list[list[str]]:
    """Keep table structure: parts lists often put N stacked lines in one cell per column.

    If several columns in a row carry the same number (>1) of lines, split that row into N real rows
    instead of flattening it into one long string.
    """
    out: list[list[str]] = []
    for row in rows:
        cells = [(c or "") for c in row]
        lines = [[ln for ln in c.split("\n") if ln.strip()] for c in cells]
        counts = Counter(len(ls) for ls in lines if len(ls) > 1)
        if counts:
            n, votes = counts.most_common(1)[0]
            if votes >= 2:
                for k in range(n):
                    out.append([_clean_cell(ls[k]) if len(ls) == n else (_clean_cell(" ".join(ls)) if k == 0 else "")
                                for ls in lines])
                continue
        out.append([_clean_cell(c) for c in cells])
    return [r for r in out if any(r)]


def rows_from_words(page, table) -> list[list[str]]:
    """Rebuild rows from word positions: one row per text line, words assigned to column x-ranges.

    A line whose key (first) column is empty is a wrapped continuation and is merged into the previous row.
    """
    xs = sorted({round(c[0]) for c in table.cells if c})
    if len(xs) < 2:
        return []
    bounds = []  # merge x0 values closer than 6pt
    for x in xs:
        if not bounds or x - bounds[-1] > 6:
            bounds.append(x)
    ncol = len(bounds)
    hdr_bottom = table.bbox[1]  # header lines become the first (merged) row; detected header boxes overshoot
    x0, y0, x1, y1 = table.bbox
    words = [w for w in page.get_text("words") if w[0] >= x0 - 2 and w[2] <= x1 + 2 and w[1] >= hdr_bottom - 1 and w[3] <= y1 + 2]
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list] = []
    for w in words:
        cy = (w[1] + w[3]) / 2
        if lines and abs(cy - lines[-1][0]) <= 3:
            lines[-1][1].append(w)
        else:
            lines.append([cy, [w]])
    rows: list[list[str]] = []
    for _, ws in lines:
        cells = [""] * ncol
        for w in sorted(ws, key=lambda w: w[0]):
            col = max(i for i, b in enumerate(bounds) if w[0] >= b - 3) if w[0] >= bounds[0] - 3 else 0
            cells[col] = (cells[col] + " " + w[4]).strip()
        cells = [_clean_cell(c) for c in cells]
        if not any(cells):
            continue
        if rows and not cells[0] and not (ncol > 1 and cells[1] and cells[1].isdigit()):
            rows[-1] = [(a + " " + b).strip() if b else a for a, b in zip(rows[-1], cells)]
        else:
            rows.append(cells)
    return rows


def _looks_like_heading(t: str) -> bool:
    t = t.strip()
    if len(t) > 90 or "\n" in t.strip():
        return False
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and (sum(c.isupper() for c in letters) / len(letters) > 0.8 or re.match(r"^\d+(\.\d+)*\s+\w", t) is not None)


def _chunk_text(blocks: list[tuple[str, bool]]) -> list[str]:
    """Chunk by structure: start a new chunk at headings, cap chunks at ~CHUNK_CHARS."""
    chunks: list[str] = []
    cur = ""
    for text, is_heading in blocks:
        text = re.sub(r"[ \t]+", " ", text).strip()
        if not text:
            continue
        if cur and (is_heading or len(cur) + len(text) > CHUNK_CHARS) and len(cur) >= 120:
            chunks.append(cur.strip())
            cur = ""
        cur += ("\n" if cur else "") + text
    if cur.strip():
        if chunks and len(cur) < 120:
            chunks[-1] += "\n" + cur.strip()
        else:
            chunks.append(cur.strip())
    return [c for c in chunks if len(re.sub(r"\s", "", c)) >= 40]


def _nearest_caption(bbox, captions: list[tuple[list[float], str]]) -> Optional[str]:
    best, dist = None, 1e9
    for cb, t in captions:
        d = min(abs(cb[1] - bbox[3]), abs(bbox[1] - cb[3]))
        if d < dist and d < 120:
            best, dist = t, d
    return re.sub(r"\s+", " ", best).strip() if best else None


# ------------------------------------------------- regions -> units (stage 2)
def regions_to_units(routed: RoutedDoc, s: Settings) -> list[Unit]:
    import pymupdf

    doc = pymupdf.open(routed.path)
    out: list[Unit] = []
    fig_dir = s.artefact_dir / "figures"
    tab_dir = s.artefact_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    rel_src = _rel(Path(routed.path), s)
    for r in routed.regions:
        page = doc[r.page - 1]
        if r.kind == "text":
            uid = f"{routed.doc_id}-p{r.page:03d}-t{r.order:02d}"
            out.append(Unit(type="text", search_text=r.text, artefact={"text": r.text},
                            provenance=Provenance(document=routed.doc_id, page=r.page, unit_id=uid,
                                                  source_path=rel_src), meta={k: v for k, v in r.meta.items()}))
        elif r.kind == "figure":
            uid = f"{routed.doc_id}-p{r.page:03d}-f{r.order}"
            img_path = fig_dir / f"{uid}.png"
            _export_figure(doc, page, r, img_path)
            out.append(Unit(type="figure", search_text="", artefact={"image_path": _rel(img_path, s)},
                            provenance=Provenance(document=routed.doc_id, page=r.page, unit_id=uid, bbox=r.bbox,
                                                  source_path=rel_src),
                            meta={"pdf_caption": r.meta.get("pdf_caption"), "figure_source": r.meta.get("source")}))
        elif r.kind == "table":
            uid = f"{routed.doc_id}-p{r.page:03d}-tb{r.order}"
            img_path = tab_dir / f"{uid}.png"
            page.get_pixmap(clip=pymupdf.Rect(r.bbox), dpi=130).save(img_path)
            out.append(Unit(type="table", search_text="",
                            artefact={"columns": r.meta["columns"], "rows": r.meta["rows"], "image_path": _rel(img_path, s)},
                            provenance=Provenance(document=routed.doc_id, page=r.page, unit_id=uid, bbox=r.bbox,
                                                  source_path=rel_src),
                            meta={"pdf_caption": r.meta.get("pdf_caption"), "heading": _page_heading(routed, r.page)}))
    return out


def _page_heading(routed: RoutedDoc, page: int) -> str:
    for r in routed.regions:
        if r.page == page and r.kind == "text":
            return r.text.split("\n")[0][:120]
    return ""


def _export_figure(doc, page, r: Region, out: Path) -> None:
    """Embedded raster where possible (original pixels), else render the bounding box."""
    import pymupdf

    xref = r.meta.get("xref") or 0
    if xref:
        try:
            pix = pymupdf.Pixmap(doc, xref)
            if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            if pix.width >= 200 and pix.height >= 200:
                pix.save(out)
                return
        except Exception:
            pass
    page.get_pixmap(clip=pymupdf.Rect(r.bbox), dpi=150).save(out)


def _rel(p: Path, s: Settings) -> str:
    try:
        return str(Path(p).resolve().relative_to(s.data_dir.resolve()))
    except ValueError:
        return str(p)


# ------------------------------------------------------------ OCR engines
def make_ocr_fn(s: Settings, client=None) -> tuple[Optional[OcrFn], str]:
    """Pick the OCR engine: Tesseract if installed, else the vision model (capped by MAX_OCR_CALLS)."""
    engine = s.ocr_engine
    if engine in ("auto", "tesseract") and tesseract_available():
        return _tesseract_ocr(s), "tesseract"
    if engine == "tesseract":
        return None, "none (tesseract not installed)"
    if engine in ("auto", "vision") and client is not None and s.api_key and s.max_ocr_calls > 0:
        return _vision_ocr(s, client), "vision"
    return None, "none"


def _tesseract_ocr(s: Settings) -> OcrFn:
    def fn(page, pno: int) -> OcrResult:
        import io

        import pytesseract
        from PIL import Image

        img = Image.open(io.BytesIO(page.get_pixmap(dpi=200).tobytes("png")))
        d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        words = [(w, float(c)) for w, c in zip(d["text"], d["conf"]) if w.strip() and float(c) >= 0]
        conf = sum(c for _, c in words) / len(words) if words else 0.0
        return ocr_gate(" ".join(w for w, _ in words), conf, "tesseract", s)

    return fn


def _vision_ocr(s: Settings, client) -> OcrFn:
    used = {"n": 0}
    cache_dir = s.cache_dir / "ocr"
    cache_dir.mkdir(parents=True, exist_ok=True)

    def fn(page, pno: int) -> OcrResult:
        import hashlib

        png = page.get_pixmap(dpi=150).tobytes("png")
        key = hashlib.sha256(png).hexdigest()
        cpath = cache_dir / f"{key}.json"
        if cpath.exists():
            c = json.loads(cpath.read_text())
            return ocr_gate(c["text"], c.get("confidence"), "vision(cached)", s)
        if used["n"] >= s.max_ocr_calls:
            return OcrResult("", "vision", None, 1.0, False, f"MAX_OCR_CALLS={s.max_ocr_calls} reached (budget)")
        used["n"] += 1
        tmp = cache_dir / f"{key}.png"
        tmp.write_bytes(png)
        prompt = ("Transcribe all text on this scanned manual page verbatim, in reading order. Write [illegible] for "
                  "anything you cannot read. Do not describe images. On the final line write LEGIBILITY: <0-100>.")
        try:
            res = client.vision(s.vision_model, prompt, [tmp], kind="ocr", max_tokens=2000)
        except Exception as e:  # never index on failure
            return OcrResult("", "vision", None, 1.0, False, f"vision OCR failed: {e}")
        finally:
            tmp.unlink(missing_ok=True)
        m = re.search(r"LEGIBILITY:\s*(\d+)", res.text)
        conf = float(m.group(1)) if m else None
        text = re.sub(r"LEGIBILITY:\s*\d+\s*$", "", res.text).strip()
        cpath.write_text(json.dumps({"text": text, "confidence": conf, "model": res.model}))
        return ocr_gate(text, conf, "vision", s)

    return fn


# ------------------------------------------------------------- loaders
@dataclass
class LoadResult:
    corpus: str
    units: list[Unit]
    gold: list[dict[str, Any]] = field(default_factory=list)
    routing: list[dict[str, Any]] = field(default_factory=list)
    review_queue: list[dict[str, Any]] = field(default_factory=list)


class Loader(Protocol):
    name: str

    def load(self, s: Settings, ocr_fn: Optional[OcrFn] = None) -> LoadResult: ...


def _categorise(question: str) -> str:
    q = question.lower()
    if re.search(r"part number|stock number|\bnsn\b|\bp/n\b", q):
        return "part_lookup"
    if re.search(r"includ|come with|separate|sold|kit|set\b|order", q):
        return "included_or_separate"
    if re.search(r"replace|check|inspect|reuse|service", q):
        return "replace_or_check"
    return "other"


def clean_context(ctx: str) -> str:
    """Drop stray caption text that some Enginuity records carry after the explanation."""
    ctx = ctx.strip()
    m = re.search(r"(?<=[.!?])\s+(?:Figure|FIGURE|Fig\.)\s*\d+.*$", ctx, flags=re.S)
    if m:
        ctx = ctx[: m.start()].strip()
    return ctx


class EnginuityTask2Loader:
    """Enginuity Bench Task 2: 12 figure pages, 15 parts-list tables (TSV + PNG), 60 QA records.

    Each shipped artefact file is a single rendered manual page, so provenance is
    document = the artefact file, page = 1 (the only page), plus the printed TM page label when captioning finds it.
    """

    name = "enginuity"

    def __init__(self, root: Path):
        self.root = root

    def load(self, s: Settings, ocr_fn=None) -> LoadResult:
        root = self.root
        units: list[Unit] = []
        for f in sorted((root / "figures").glob("figure_*")):
            n = re.search(r"figure_(\d+)", f.name).group(1)  # type: ignore[union-attr]
            uid = f"eng-fig-{n}"
            units.append(Unit(type="figure", artefact={"image_path": _rel(f, s)},
                              provenance=Provenance(document=f"enginuity/{f.name}", page=1, unit_id=uid,
                                                    source_path=_rel(f, s)),
                              meta={"figure_set": n}))
        for f in sorted((root / "table_data").glob("table_*.tsv")):
            m = re.search(r"table_(\d+)_(\d+)", f.stem)
            n, k = m.group(1), m.group(2)  # type: ignore[union-attr]
            with open(f, newline="", encoding="utf-8") as fh:
                rows = [[c.strip() for c in r] for r in csv.reader(fh, delimiter="\t")]
            columns, body = rows[0], [r + [""] * (len(rows[0]) - len(r)) for r in rows[1:] if any(c for c in r)]
            png = root / "tables" / f"{f.stem}.png"
            uid = f"eng-tab-{n}-{k}"
            units.append(Unit(type="table",
                              artefact={"columns": columns, "rows": body, "image_path": _rel(png, s) if png.exists() else None},
                              provenance=Provenance(document=f"enginuity/{png.name}", page=1, unit_id=uid,
                                                    source_path=_rel(png if png.exists() else f, s)),
                              meta={"figure_set": n, "tsv": _rel(f, s), "pairs_with": f"eng-fig-{n}"}))
        gold = []
        recs = json.loads((root / "qa_dataset.json").read_text())
        for i, r in enumerate(recs, start=1):
            fig_n = re.search(r"figure_(\d+)", r["figure"]).group(1)  # type: ignore[union-attr]
            tabs = [re.search(r"table_(\d+)_(\d+)", t) for t in r["tsv"]]
            gold.append({
                "qid": f"eng-q{i:02d}",
                "corpus": "enginuity",
                "question": r["question"],
                "answer": r["answer"],
                "context": clean_context(r.get("context", "")),
                "category": _categorise(r["question"]),
                "match": "unit",
                "gold": {
                    "figure": [f"eng-fig-{fig_n}"],
                    "table": [f"eng-tab-{m.group(1)}-{m.group(2)}" for m in tabs if m],
                },
            })
        return LoadResult(corpus=self.name, units=units, gold=gold)


class PdfLoader:
    """Any PDF(s): route, OCR-gate and extract. Document id = file stem."""

    name = "pdf"

    def __init__(self, paths: list[Path], name: str = "pdf"):
        self.paths = paths
        self.name = name

    def load(self, s: Settings, ocr_fn=None) -> LoadResult:
        units: list[Unit] = []
        routing, review = [], []
        for p in self.paths:
            routed = route_pdf(p, p.stem, s, ocr_fn)
            units.extend(regions_to_units(routed, s))
            routing.append({
                "document": routed.doc_id, "pages": len(routed.pages), "classes": routed.class_counts(),
                "regions": dict(Counter(r.kind for r in routed.regions)),
                "ocr_pages": sum(1 for pg in routed.pages if pg.ocr), "ocr_failed": len(routed.review_queue),
                "page_detail": [asdict(pg) for pg in routed.pages],
            })
            review.extend(routed.review_queue)
        return LoadResult(corpus=self.name, units=units, routing=routing, review_queue=review)


class ViDoReLoader(PdfLoader):
    """ViDoRe v3 Industrial: our own routing over the downloaded PDFs + page-level gold from qrels (English only)."""

    name = "vidore"

    def __init__(self, root: Path):
        self.root = root
        super().__init__(sorted((root / "pdfs").glob("*.pdf")), "vidore")

    def load(self, s: Settings, ocr_fn=None) -> LoadResult:
        res = super().load(s, ocr_fn)
        res.corpus = self.name
        res.gold = self.build_gold({p.stem for p in self.paths})
        return res

    def build_gold(self, docs: set[str]) -> list[dict[str, Any]]:
        import pandas as pd

        q = pd.read_parquet(next((self.root / "queries").glob("*.parquet")))
        r = pd.read_parquet(next((self.root / "qrels").glob("*.parquet")))
        cmap = pd.read_csv(self.root / "corpus_map.csv")
        q = q[q.language == "english"]
        r = r.merge(cmap, on="corpus_id")
        r = r[r.query_id.isin(q.query_id) & (r.score >= 1)]
        gold = []
        for qid, grp in r.groupby("query_id"):
            if not set(grp.doc_id) <= docs:
                continue  # keep only queries whose evidence lies inside the PDFs we have
            types = [t for a in grp.content_type for t in a]
            if any(t == "Table" for t in types):
                qtype = "table"
            elif any(t in ("Image", "Infographic", "Chart") for t in types):
                qtype = "figure"
            else:
                qtype = "text"
            row = q[q.query_id == qid].iloc[0]
            pages = sorted({(d, int(p) + 1) for d, p in zip(grp.doc_id, grp.page_number_in_doc)})
            gold.append({
                "qid": f"vid-q{int(qid)}",
                "corpus": "vidore",
                "question": row["query"],
                "answer": str(row.get("answer", "")),
                "category": str(row.get("query_format", "")),
                "match": "page",
                "qtype": qtype,
                "gold_pages": [{"document": d, "page": p} for d, p in pages],
                "gold_content_types": sorted(set(types)),
            })
        return gold


def default_loaders(s: Settings, corpora: list[str]) -> list[Loader]:
    out: list[Loader] = []
    for c in corpora:
        if c == "enginuity":
            out.append(EnginuityTask2Loader(s.data_dir / "enginuity" / "task-2-question-answering"))
        elif c == "vidore":
            out.append(ViDoReLoader(s.data_dir / "vidore"))
        elif c.startswith("pdf:"):
            out.append(PdfLoader([Path(p) if Path(p).is_absolute() else s.data_dir / p for p in c[4:].split("+")], "pdf"))
        else:
            raise ValueError(f"unknown corpus '{c}' (use enginuity, vidore, pdf:<path>[+<path>])")
    return out
