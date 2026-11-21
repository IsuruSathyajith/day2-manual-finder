# Lab A evaluation report: multimodal retrieval over technical manuals

Run date: 21 Nov 2026. All models are free OpenRouter slugs. The vector DB is Qdrant 1.15.4 in Docker.
Raw evidence lives in `rag/data/` (gitignored): `index_report.json`, `routing_report.json`, `review_queue.json`,
`units.jsonl`, `cache/captions.json`, `model_check.json` and `reports/*.json|md` (per-question results for every run).

## T1 Model readiness log (Stage 0)

| Role | Slug | Call OK? | Time (ms) | Notes / error |
|---|---|---|---|---|
| Embeddings | `nvidia/nemotron-3.5-embed-1b:free` | FAIL | 18,417 | 503 "Service is overloaded" after retries; still 503 on a second try |
| Embeddings (switched) | `nvidia/nemotron-3.5-embed-8b:free` | OK | 3,213 | native 4,096-dim, used untruncated (truncation quality not verified for 8b) |
| Vision / captioning | `nvidia/nemotron-3.5-super-vl:free` | OK | 33,814 | "Red" (tiny red square) |
| Text generation | `nvidia/nemotron-3-ultra-550b-a55b:free` | OK | 719 | "OK" |
| Figure answers | `nvidia/nemotron-3.5-super-vl:free` | OK | (shared) | same slug as vision, not re-called |
| Judge | `nvidia/nemotron-3.5-lightning:free` | OK | 3,061 | "OK" |

Swapping the embedder was a one-line `.env` change (`EMBED_MODEL`) plus a rebuild. Lesson: the 503 retries cost
budget too (6 calls spent on a dead endpoint before switching).

## Stage 1: routing and OCR gate

| Document | Pages | native | mixed | scanned | scanned + text layer | blank | OCR pages | failed gate |
|---|---|---|---|---|---|---|---|---|
| data-7 (TM 55-2840-241-23P) | 182 | 55 | 81 | 21 | 4 | 21 | 25 | 18 |
| TO 00-25-172CL-1 | 28 | 25 | 0 | 0 | 0 | 3 | 0 | 0 |
| TO 00-25-172CL-3 | 68 | 41 | 19 | 0 | 1 | 7 | 1 | 0 |
| TO 00-25-172CL-5 | 82 | 59 | 7 | 0 | 0 | 16 | 0 | 0 |

- OCR engine: the vision model (Tesseract isn't installed), capped by budget. Four data-7 scanned pages were OCR'd and
  passed (garbled ratio 0.00). 17 scanned pages were **not OCR'd because of the call budget**: they sit in the review
  queue and were not indexed. One invisible text layer (data-7 p.108) was flagged (garbled ratio 1.00, too few
  tokens).
- First loader we would have reached for: plain `page.get_text()` per page. It would have dropped every diagram
  (raster and vector), indexed the 21 scanned pages as near-empty text, and flattened the TM parts lists. PyMuPDF's
  table finder alone still put about 15 parts per "row" into one cell, so we rebuild rows from word positions (stage 2).

## Stage 2: enrichment

- 12 Enginuity figures captioned by the vision model (reasoning off, cached in `data/cache/captions.json`). Each
  caption carries the printed title, TM number and printed page, for example "Figure 17. Oil Filter Assembly and Sampling
  Valve, TM 9-2320-360-24P, p. 2-42".
- 37 PDF figures use their printed figure title as search text (`caption_source: pdf_text`, 0 calls).
- Tables are linearised as `column=value` rows plus caption and heading; the structured cells are kept as the artefact.
- **Rejected: 25 units.** 24 are figures with no printed title and no vision caption (budget `MAX_PDF_CAPTIONS=0`) and
  1 is a table with no rows. All are listed with reasons in `index_report.json`.
- Baseline decision for figures: **caption text** (not image embedding). Captions also serve the sources panel and
  BM25, and image embedding through OpenRouter's embeddings endpoint is untested here (it's a stretch experiment).
- Spot-check (`python -m scripts.provenance_check`): 5 of 5 sampled units resolve to document, page and an artefact on
  disk. The write-time fence refuses a unit with no page, and the model-mismatch fence refuses a query with a different
  embedder.

## Index (Stage 3)

569 units: 448 text, 49 figures, 74 tables. Embedder `nemotron-3.5-embed-8b:free`, 4,096 dimensions, cosine. The first
build took 185.7 s and 20 calls (9 captions, 2 OCR, 9 embedding batches of 64); a cached rebuild takes 61 s and 1
call. Vectors are about 9.4 MB; artefacts 14.1 MB.

Gold: 108 questions. Enginuity has 60 (unit-level gold: each question scored separately for its **figure** and its
**table**). ViDoRe has 48 English questions over the three checklists (page-level gold: 40 text, 5 figure, 3 table).

## T2 Layer A: retrieval by type (generator out of the loop, k=10, all 108 questions)

| Type | n | Recall@1 | Recall@3 | Recall@5 | MRR | Stage |
|---|---|---|---|---|---|---|
| Text | 40 | 0.475 | 0.650 | 0.750 | 0.599 | Baseline |
| Text | 40 | 0.475 | 0.650 | 0.750 | 0.599 | After fix 1 |
| Text | 40 | 0.525 | 0.725 | 0.750 | 0.642 | After fix 2 = Final |
| Figure | 65 | 0.477 | 0.831 | 0.846 | 0.651 | Baseline |
| Figure | 65 | 0.646 | 0.877 | 0.908 | 0.756 | After fix 1 |
| Figure | 65 | 0.785 | 0.938 | 0.938 | 0.856 | After fix 2 = Final |
| Table | 63 | 0.381 | 0.905 | 0.937 | 0.645 | Baseline |
| Table | 63 | 0.206 | 0.889 | 0.937 | 0.555 | After fix 1 |
| Table | 63 | 0.079 | 0.889 | 0.952 | 0.486 | After fix 2 = Final |

**Read the table R@1 column carefully.** Every Enginuity question has two gold units, a figure and its parts table, and
only one can be rank 1. Both fixes push the figure above its own table, so table R@1 falls while table R@5 holds or
rises. The answer step still returns a gold artefact either way (the figure at rank 1, its table at rank 2). The
part-number lookups, where the table is the better artefact, are the case to watch (see Limitations).

## T3 Failure-mode log (Stage 4)

| # | Symptom and question IDs | Root cause | Change made | Before | After |
|---|---|---|---|---|---|
| 1 | "Right text, wrong figure / figure not retrievable": part-name questions find the parts table but not the diagram, e.g. eng-q02, q04, q06, q08 (figure missing from top 5); part_lookup R@5 0.50. | The vision caption's LABELS are bare callout numbers (1, 2, 3…), so a query naming "PLATE, CYLINDER BLK" has nothing to match on the figure unit. | Added callout-to-description terms from the figure's own parts list to the figure search text (`FIGURE_PARTS_TERMS=true`). Only 12 figure texts re-embedded: **1 call**. | Figure R@5 0.846, MRR 0.651; part_lookup R@5 0.50 | Figure R@5 0.908, MRR 0.756; part_lookup R@5 0.75. 4 entered the top 5, 0 left. |
| 2 | "Exact identifiers smeared": queries quoting part names or codes ("INSERT, SCREW", "SCREW, CAP, HEX", "96906") rank data-7 parts lists or prose above the gold, e.g. eng-q07, q09, q10; text R@3 0.65. | Dense vectors blur exact tokens such as part numbers and quoted nomenclature. | BM25 over the same search texts, min-max fused with the vector score, `HYBRID_ALPHA=0.3` (swept 0.2 / 0.3 / 0.5). **0 calls** (query embeddings cached). | Text R@1 0.475, R@3 0.650, MRR 0.599; figure MRR 0.756 | Text R@1 0.525, R@3 0.725, MRR 0.642; figure MRR 0.856; part_lookup R@5 0.875. 5 entered the top 5 (eng-q07, q09, q10 ×2, vid-q70), 2 left (eng-q14 [table], vid-q42). |

Caveat: alpha was tuned on the same 108 questions we report on; there is no separate dev split.

Cost lever: captions, OCR and embeddings are cached by content, so the fix-1 rebuild cost 1 embedding call instead of
21, and every Layer A re-run after the first costs 0.

## T4 Layers B and C summary (Stage 6)

Free-tier constraint: 50 requests a day, and 47 were used today. Layer B ran on a **4-question stratified sample**,
which is too small for conclusions. Re-run tomorrow with `python -m eval.run_eval --label final_b --layers B,C --sample 20`.

| Layer | Metric | Value | How measured / sample size |
|---|---|---|---|
| B | Answer correctness | 0.83 | LLM judge (`nemotron-3.5-lightning:free`, temp 0, fixed prompt), n=3 answered |
| B | Faithfulness | 1.0 (judge) | judge checks the answer against the top-3 sources, n=3. Manual five-answer UI check: still to do (E8.6) |
| B | Citation accuracy | 0.25 | cited unit is gold (unit-level or page-level), n=4 |
| B | Wrong-source rate | 0.67 (2 of 3 answered) | eng-q10: cited table 08, gold is table 02; "SCREW, CAP, HEX" is in several parts lists and the question names no assembly. vid-q85: correct answer "TO 00-25-234" cited from CL-3 p.8 while the gold page is CL-5 p.9; the same fact is printed in both checklists, so page-level gold undercounts. |
| B | Artefact correctness | 0.25 | returned artefact is gold, n=4 |
| B | Abstentions | 1 of 4 | vid-q239 abstained: the retrieved text didn't contain the stowage location. That's a retrieval miss, handled fail-closed. |
| C | Latency p50 / p95 | retrieval 134 / 144 ms (cached query embedding); about 2.2 s with a fresh embedding. Generation: 1.2 to 3.8 s per answer, single samples | per-request timings |
| C | Calls per query | 2 for a new question (embed + generate), 1 when the question embedding is cached | `calls` field on every /query response |
| C | Ingestion time and index size | first build 185.7 s and 20 calls; cached rebuild 61 s and 1 call; 9.4 MB vectors, 14.1 MB artefacts | `index_report.json` |
| C | Queries per minute under the cap | 9 a minute at 2 calls per query (throttle 18 a minute); **about 25 a day** on the 50-a-day tier | ledger in `data/cache/call_ledger.json` |

## T5 Demo checklist (Stage 7)

- [x] Figure question: "Show the oil filter assembly and sampling valve diagram" returns the real image, cited
      `enginuity/figure_04.png › p.1 (TM 9-2320-360-24P, printed p. 2-42) › eng-fig-04`, with the paired table at rank 2.
- [ ] Table question in the UI (e.g. "What part number corresponds to the PLATE, CYLINDER BLK?"): screenshot to take.
- [ ] Text question in the UI (a ViDoRe example chip): screenshot to take.
- [x] A question the system should refuse: vid-q239 abstained and said why. The "Boeing 747 tyre pressure" example chip is there for the live demo.
- [x] One known weakness, with its number: table R@1 is 0.079 because the figure outranks its own table (below).
- [ ] Status badge healthy, then a degraded state shown (set `TEXT_MODEL=bogus/model:free`, restart: the badge reports "not listed on OpenRouter").

## Stage 0 prediction versus result

Recorded before any metric (`docs/stage0_prediction.txt`): "tables will retrieve worst". By R@5 that was wrong: text was
worst (0.75), and tables were best (0.94 to 0.95). By R@1 it held, but for a different reason than predicted: the
figure and its own table compete for rank 1. The surprise was figures. We expected captions to be the weak link; once
captioned with title, TM and page, figures reached the top 5 85% of the time, and the remaining misses were about part
names, not visuals.

## Limitations a polished demo would hide

- **Table vs figure at rank 1.** For part-number questions the table is the better artefact, but the fused ranking now
  usually puts the figure first, so the UI shows the diagram plus a written answer citing the table as [S2] instead of
  the highlighted rows. A fix would be type-aware routing (part-number or quantity questions prefer the table), measured
  as a third change.
- **Page-level gold** (ViDoRe) counts a correct answer from a duplicate page in another checklist as a wrong source.
- **OCR coverage is budget-bound**: 17 of 21 scanned data-7 pages are unindexed (they're in the review queue, not
  silently indexed). Vision-model "legibility" self-scores were all 100, so they are not a calibrated confidence;
  Tesseract would give a real one.
- **Ground truth quality**: Enginuity TSVs are LLM-extracted, and some questions are vague ("If I'm doing an internal
  repair, do I need to order components individually?", eng-q42) or carry odd gold ("part number 96906" is a CAGE
  code, eng-q09).
- **Layer B n=4** on a 50-a-day key.

## Definition of done: status

- [x] Corpus loaded (evidence-labelled sets plus a real manual); models verified live (T1).
- [x] Content routed; scanned pages OCR'd behind a gate; failures flagged in the review queue.
- [x] Figures and tables extracted with document > page > id provenance.
- [x] Figures captioned and tables linearised (cached); unenrichable units rejected with reasons.
- [x] Mixed index in Qdrant with provenance and type in the payload; embedding model recorded and checked.
- [x] Retrieval returns units with citations, filterable by type.
- [x] Answer step returns the real figure or table plus page; abstains when nothing is sourced.
- [x] UI end to end: query box, examples, real artefact, citation, sources panel, status badge, loading and error states.
- [x] Layer A by type with a baseline before tuning; two failure modes fixed with before and after numbers.
- [~] Layers B and C reported, but on a 4-question sample. Provenance note written (`docs/PROVENANCE_AND_DATA_HANDLING.md`).
      Reflection: draft below; your team should edit it.

## Reflection (draft for the team to edit)

Enrichment choices mattered more than model choices. A search-oriented caption prompt that asks for the printed title,
TM number and page made figures retrievable *and* gave the citation a human-meaningful page label at no extra cost.
The single biggest move for figures came from noticing that captions list callout numbers, not part names, and
borrowing the names from the figure's own parts list (figure MRR 0.65 to 0.76). BM25 fusion then fixed exact
nomenclature and part numbers (part_lookup R@5 0.50 to 0.875 across both fixes). The UI shows the artefact first and
keeps the sources panel always visible, because the engineer's question is "can I trust this?", not "is this fluent?".

Latency and cost reality: retrieval is around 0.1 to 2 s. Free-tier generation is 1 to 4 s when the endpoint is warm,
but captioning took about 30 s a figure and one embedder was simply down (503). The daily cap, not latency, is the
binding constraint: about 25 answered questions a day on the free tier. Every expensive step had to be cached and
batched to finish the lab at all.

Grounding ladder: this system sits at **retrieve**. Nothing is fine-tuned or distilled. Grounding comes from returning
the original artefact with provenance and refusing when nothing is sourced. Fine-tuning a captioner on TM diagrams would
be the next rung if caption quality limited recall, but the measurements say ranking and identifiers do.
