"""Wiring tests: no network, no key, no quota. A fake client stands in for OpenRouter."""
from __future__ import annotations

import dataclasses
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest

from app.config import ConfigError, load_settings
from app.enrich import Enricher, caption_is_usable, linearise_table, parse_caption
from app.generate import answer
from app.ingest import PdfLoader, explode_rows, garbled_ratio, ocr_gate, route_pdf
from app.openrouter import ChatResult, OpenRouterClient
from app.retrieve import Hit, IndexMismatch, Retriever, check_index
from app.schemas import Provenance, Unit
from app.store import MemoryStore
from eval.metrics import aggregate, per_question


# ------------------------------------------------------------------ fixtures
class FakeClient:
    """Deterministic bag-of-words embeddings + canned captions. Never touches the network."""

    def __init__(self):
        self.calls = 0

    def embed_texts(self, texts, model=None, kind="embed"):
        self.calls += 1
        out = np.zeros((len(texts), 128), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % 128] += 1
            out[i] /= np.linalg.norm(out[i]) or 1
        return out

    def caption(self, image_path, prompt, prompt_version):
        self.calls += 1
        return {"caption": ("TITLE: Figure 3. Relay control wiring diagram\nDOCUMENT: TM 1-2-3\nPAGE: 2-7\n"
                            "SYSTEM: relay control wiring harness\nLABELS: K1, K2, 12, 14\nDESCRIPTION: Wiring diagram of "
                            "the relay control circuit showing relays K1 and K2, connector pins, ground straps and the "
                            "harness routing used when tracing an electrical fault in the control box."),
                "model": "fake", "cached": False}

    def chat(self, model, messages, **kw):
        self.calls += 1
        return ChatResult("Torque the bolts to 25 Nm [S1].\nROWS: 1", model, 1.0)

    def vision(self, model, prompt, paths, **kw):
        self.calls += 1
        return ChatResult("The relay wiring is shown in [S1].", model, 1.0)


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    s = load_settings()
    return dataclasses.replace(s, data_dir=tmp_path, vector_backend="memory", api_key="", embed_dimensions=128,
                               max_pdf_captions=5, figure_text_mode="caption", table_text_mode="linearised",
                               hybrid_alpha=0.0, min_score=0.0)


@pytest.fixture()
def synthetic_pdf(tmp_path) -> Path:
    """Two pages: native text + ruled torque table + a figure image; then an image-only 'scanned' page."""
    import pymupdf
    from PIL import Image, ImageDraw

    img = tmp_path / "fig.png"
    im = Image.new("RGB", (600, 400), "white")
    d = ImageDraw.Draw(im)
    for x in range(20, 580, 40):
        d.line([(x, 20), (x, 380)], fill="black", width=3)
    im.save(img)
    scan = tmp_path / "scan.png"
    Image.new("RGB", (1200, 1600), (235, 235, 235)).save(scan)

    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 60), "SECTION 2 MAINTENANCE OF THE CONTROL BOX", fontsize=12)
    p.insert_textbox(pymupdf.Rect(72, 80, 540, 200),
                     "Before removing the control box cover, disconnect the battery. Inspect the relay control "
                     "wiring for chafing and check every connector for corrosion before reassembly. " * 2, fontsize=10)
    # ruled table
    x0, y0, cw, rh = 72, 220, 150, 20
    rows = [["Fastener", "Torque Nm", "Qty"], ["Cover bolt", "25", "4"], ["Relay screw", "3", "6"], ["Ground strap nut", "12", "2"]]
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            rect = pymupdf.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
            p.draw_rect(rect, color=(0, 0, 0), width=0.8)
            p.insert_text((rect.x0 + 4, rect.y1 - 6), val, fontsize=9)
    p.insert_text((72, 320), "Table 2-1. Control box torque values", fontsize=9)
    p.insert_image(pymupdf.Rect(72, 340, 432, 580), filename=str(img))
    p.insert_text((72, 600), "Figure 3. Relay control wiring", fontsize=9)
    p2 = doc.new_page()
    p2.insert_image(p2.rect, filename=str(scan))
    out = tmp_path / "manual.pdf"
    doc.save(out)
    return out


# --------------------------------------------------------------------- tests
def test_missing_key_stops_before_any_call(settings):
    client = OpenRouterClient(settings)
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        client.embed_texts(["hello"])


def test_paid_slug_is_refused(settings):
    s = dataclasses.replace(settings, api_key="sk-or-v1-test", text_model="openai/gpt-5")
    assert any("not a free slug" in p for p in s.problems())
    with pytest.raises(ConfigError, match="not a free"):
        s.require_free_slug("openai/gpt-5")


def test_store_rejects_unit_without_page(settings):
    store = MemoryStore(settings)
    store.reset(4)
    bad = Unit(type="figure", search_text="diagram", provenance=Provenance(document="TM", page=None, unit_id="b1"))
    good = Unit(type="text", search_text="text", artefact={"text": "text"},
                provenance=Provenance(document="TM", page=2, unit_id="g1"))
    n, rej = store.upsert([bad, good], np.eye(2, 4, dtype=np.float32), "m")
    assert n == 1 and rej[0].unit_id == "b1" and "page" in rej[0].reason
    assert store.get("b1") is None and store.get("g1")["page"] == 2


def test_ocr_gate_flags_garbage():
    s = load_settings()
    assert garbled_ratio("The relay control wiring is shown on the next page of this manual.") < 0.1
    assert garbled_ratio("~~ |}{ ,., ;; xkcd qwrtp ##%% ' ' ' ") > 0.5
    assert not ocr_gate("~~ |}{ ,., ;; ##%% ' ' '", 90.0, "t", s).passed
    assert not ocr_gate("The relay control wiring is shown on the next page here.", 20.0, "t", s).passed


def test_router_classifies_pages_and_flags_scans(synthetic_pdf, settings):
    routed = route_pdf(synthetic_pdf, "manual", settings, ocr_fn=None)
    cls = {p.page: p.cls for p in routed.pages}
    assert cls[1] == "mixed" and cls[2] == "scanned"
    kinds = {(r.kind, r.page) for r in routed.regions}
    assert ("text", 1) in kinds and ("figure", 1) in kinds and ("table", 1) in kinds
    assert not any(r.page == 2 for r in routed.regions), "a scan without OCR must never produce units"
    assert routed.review_queue and routed.review_queue[0]["page"] == 2
    fig = next(r for r in routed.regions if r.kind == "figure")
    assert fig.meta["pdf_caption"].startswith("Figure 3")


def test_explode_rows_keeps_structure():
    rows = explode_rows([["1\n2\n3", "A-1\nA-2\nA-3", "BOLT . . . .\nNUT\nWASHER"]])
    assert rows == [["1", "A-1", "BOLT"], ["2", "A-2", "NUT"], ["3", "A-3", "WASHER"]]


def test_caption_parsing_and_rejection():
    p = parse_caption("TITLE: Fig 1\nSYSTEM: fuel pump\nDESCRIPTION: a b")
    assert p["title"] == "Fig 1" and p["system"] == "fuel pump"
    assert not caption_is_usable("")[0]
    assert not caption_is_usable("A technical diagram.")[0]


def test_linearise_keeps_artefact_separate():
    cols, rows = ["item", "part"], [["1", "ABC-1"], ["2", "XYZ-2"]]
    txt = linearise_table(cols, rows, "Parts list", "Fuel pump")
    assert "item=1; part=ABC-1" in txt and txt.startswith("Table: Parts list")
    assert rows == [["1", "ABC-1"], ["2", "XYZ-2"]]


def test_end_to_end_pipeline_retrieve_and_answer(synthetic_pdf, settings):
    fake = FakeClient()
    units = PdfLoader([synthetic_pdf]).load(settings).units
    enr = Enricher(settings, fake)
    kept = enr.run(units)
    assert {u.type for u in kept} == {"text", "figure", "table"}
    assert all(u.provenance.is_sourced() for u in kept)
    store = MemoryStore(settings)
    store.reset(128)
    n, rej = store.upsert(kept, fake.embed_texts([u.search_text for u in kept]), settings.embed_model)
    assert n == len(kept) and not rej
    settings.index_report_path.write_text(
        f'{{"embed_model": "{settings.embed_model}", "dimensions": 128, "vector_backend": "memory"}}')
    r = Retriever(settings, store, fake)  # type: ignore[arg-type]

    hits = r.search("show the relay control wiring diagram", k=3)
    assert hits[0].type == "figure"
    resp = answer("show the relay control wiring diagram", hits, settings, fake)  # type: ignore[arg-type]
    assert resp.status == "answered" and resp.artefact.type == "figure" and resp.artefact.url.startswith("/artefact/")
    assert resp.citation and "p.1" in resp.citation

    hits = r.search("torque fastener cover bolt Nm", k=3, type_filter="table")
    assert all(h.type == "table" for h in hits)
    resp = answer("torque for cover bolt", hits, settings, fake)  # type: ignore[arg-type]
    assert resp.artefact.rows and resp.artefact.columns and resp.artefact.highlight_rows == [0]


def test_answer_abstains_when_nothing_sourced(settings):
    unsourced = Hit({"unit_id": "x", "type": "figure", "document": "TM", "page": None, "search_text": "a"}, 0.9, 1, 0.9)
    resp = answer("anything", [unsourced], settings, FakeClient())  # type: ignore[arg-type]
    assert resp.status == "abstained" and resp.citation is None and resp.artefact is None
    assert "document > page > unit id" in resp.abstain_reason


def test_index_model_mismatch_refuses(settings):
    settings.index_report_path.write_text('{"embed_model": "other/model:free", "dimensions": 128}')
    with pytest.raises(IndexMismatch, match="rebuild"):
        check_index(settings)


def test_metrics_by_type():
    g = {"qid": "q1", "corpus": "enginuity", "match": "unit", "gold": {"figure": ["f1"], "table": ["t1", "t2"]}}
    hits = [{"unit_id": u, "rank": i + 1, "document": "d", "page": 1} for i, u in enumerate(["x", "t2", "f1"])]
    rows = per_question(g, hits)
    agg = aggregate(rows)
    assert agg["figure"]["recall@1"] == 0 and agg["figure"]["recall@3"] == 1 and agg["figure"]["mrr"] == round(1 / 3, 3)
    assert agg["table"]["recall@3"] == 1 and agg["table"]["mrr"] == 0.5


def test_artefact_path_guard(settings, monkeypatch):
    from fastapi import HTTPException

    import app.server as server

    monkeypatch.setattr(server, "s", settings)
    (settings.data_dir / "ok.png").write_bytes(b"x")
    assert server._safe_path("ok.png").name == "ok.png"
    with pytest.raises(HTTPException):
        server._safe_path("../../etc/passwd")
