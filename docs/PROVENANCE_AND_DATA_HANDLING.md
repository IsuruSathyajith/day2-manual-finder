# Provenance and data-handling note (E9.2)

## How provenance travels through each stage

| Stage | What carries provenance | How it is enforced |
|---|---|---|
| 1 Parse and route (`ingest.route_pdf`) | Every region is created with its 1-based page number and bounding box. | Regions are only emitted from a page object, so a region without a page cannot exist. |
| 2 Extract (`ingest.regions_to_units`, loaders) | Each `Unit` gets `Provenance(document, page, unit_id, bbox, source_path)`. Unit ids encode the location, for example `data-7-p076-f0` or `TO_00-25-172CL-3-p022-f0`. | Enginuity artefacts ship as single rendered manual pages: document = the artefact file, page = 1. The printed TM number and page label (for example `TM 9-2320-360-24P, printed p. 2-42`) are read during captioning and stored in `meta`. |
| 3 Enrich (`enrich.Enricher`) | `search_text` (what we embed) is added. The artefact (image path, structured cells, text span) is left untouched. | Units without resolvable provenance, a usable caption or rows are rejected with a reason. The rejections are listed in `data/index_report.json`. |
| 4 Embed and upsert (`store.VectorStore.upsert`) | The payload holds `document`, `page`, `unit_id`, `type`, `bbox`, `source_path`, the artefact and `embed_model`. | Fail closed at write time: a unit missing any of document, page or unit id is refused and logged (`scripts/provenance_check.py` demonstrates this). The index report records the embedding model, and querying with a different model is refused. |
| 5 Retrieve (`retrieve.Retriever`) | Each hit carries its payload and a human-readable citation `document › p.N (TM, printed p.) › unit_id`. | `Hit.sourced` is false when any part of the citation cannot be resolved. |
| 6 Answer (`generate.answer`) | The top **sourced** hit decides the modality, and its citation is returned with the real artefact. | Unsourced hits are dropped before the decision. If none remain, the system abstains and says why. If the model says the sources don't answer the question, it also abstains: no artefact or citation is presented. |
| 7 UI (`web/`) | The citation line sits under every answer. The sources panel (visible by default) lists every retrieved unit with type, score and citation. The cited unit is highlighted, and any unsourced unit is greyed out and labelled "no page: excluded". | No business logic lives in the UI. It only renders what the API returns. |

## Pages that fail the OCR gate

Scanned pages (little or no text layer plus a page-filling image) go to OCR: Tesseract if installed, otherwise the vision
model, capped by `MAX_OCR_CALLS`. Pages with an embedded "invisible" OCR text layer are scored the same way. The gate
checks mean confidence (`OCR_MIN_CONF`) and a garbled-token ratio (`OCR_MAX_GARBLED`). Failing pages are **never
indexed**: they are written to `data/review_queue.json` with document, page, engine, scores, reason and a text sample,
and counted in the index report (`ocr_failed_pages`). Pages we could not OCR at all (no engine, or budget spent) take the
same path with the reason recorded, so nothing silently enters the index.

## What we would redact or restrict in a real manual set

- **Never send confidential manuals to a free endpoint.** Free endpoints are used here only because every document is
  public: Enginuity (Apache-2.0, US Army TMs) and ViDoRe (CC BY 4.0, public-release Air Force TOs). Production would
  caption and embed on a private or self-hosted endpoint so page images and text stay inside our own tenancy.
- Distribution statements: index only documents whose distribution statement allows the audience. Store the statement in
  the payload and filter on it at query time.
- Personal data in manuals and change pages (names, signatures, phone numbers in "By Order of" blocks, technician
  logs): redact before embedding, or drop those page classes at the router.
- Export-controlled technical data (ITAR/EAR): keep it in a separate collection with access control, and never route it
  to third-party model APIs.
- Caches (`data/cache/`) hold captions, OCR text and embeddings derived from the documents. They inherit the documents'
  classification and are gitignored, as are the key and the data folder.
