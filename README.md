# Rich Answers, Not Just Text: multimodal retrieval over technical manuals

Course 3 · Day 2 · Lab A. Ask a question and get back the **real figure image or the exact table rows**, with a
`document › page › unit id` citation and a sources panel. All models are **free OpenRouter endpoints** (`:free` slugs only;
anything else is refused in code). The vector DB runs locally in Docker, and nothing heavy runs on the laptop.

```
day-02-lab/
  docker-compose.yml     Qdrant (6333 REST + dashboard, 6334 gRPC)
  rag/                   the RAG service (Python, FastAPI)
    app/                 config, schemas, openrouter, ingest, enrich, store, retrieve, generate, pipeline, server, diagnostics
    eval/                metrics.py, run_eval.py  (Layers A, B, C -> data/reports/)
    scripts/             check_models, build_index, compare_reports, provenance_check
    tests/               offline wiring tests (no network, no key)
    data/                corpus, artefacts, caches, index report, qa.json (gitignored)
  web/                   Next.js App Router + TypeScript UI (QueryBox, AnswerPanel, SourcesPanel, StatusBadge)
  docs/REPORT.md         evidence templates T1 to T5, provenance note, reflection
```

## Zero-spend guarantees

| Guard | Where |
|---|---|
| Only slugs ending in `:free` (or `openrouter/free`) can be called; others raise before any request | `app/config.py` `require_free_slug` |
| A missing or malformed key stops the run before any call | `Settings.require_key` |
| Throttle to 18 requests a minute (the free tier allows 20) | `openrouter.RateLimiter` |
| Persistent daily call ledger with a hard cap (`DAILY_CALL_CAP=50`, the free-tier daily limit without purchased credits) | `openrouter.CallLedger`, `data/cache/call_ledger.json` |
| Captions, embeddings and OCR are cached by content: a re-run never pays twice | `data/cache/` |
| Health and slug checks use OpenRouter's public model list (no key, no quota) | `app/diagnostics.py` |

## Run it (one block per terminal)

```bash
# 0. once: Python env + data (about 12 MB)
python3.12 -m venv .venv && source .venv/bin/activate
pip install --only-binary=:all: -r rag/requirements.txt
cd rag
hf download enginuity2025/enginuity-bench --repo-type dataset --include "task-2-question-answering/*" --local-dir data/enginuity
hf download enginuity2025/enginuity-bench --repo-type dataset --include "task-1-component-identification/pdfs/data-7.pdf" --local-dir data/enginuity
python -m scripts.fetch_vidore            # ViDoRe labels, page map and 3 small PDFs (text-type gold)
cp .env.example .env                      # then paste OPENROUTER_API_KEY into rag/.env
```

```bash
# 1. vector DB
docker compose up -d                      # dashboard: http://localhost:6333/dashboard
```

```bash
# 2. check models, build the index, run the API   (from rag/, venv active)
python -m scripts.check_models            # T1 readiness log (about 4 calls); --listing costs 0
python -m scripts.build_index             # about 20 calls on the first run, 0 to 1 when cached
uvicorn app.server:app --port 8000
```

```bash
# 3. UI
cd web && npm install && npm run dev      # http://localhost:3000
```

```bash
# 4. evaluate (API must be running)          (from rag/)
python -m eval.run_eval --label baseline                       # Layer A, 1-2 batched calls
python -m eval.run_eval --label final --layers A,B,C --sample 8  # about 16 calls with the judge
python -m scripts.compare_reports data/reports/<before>.json data/reports/<after>.json
python -m scripts.provenance_check        # 5-unit spot check + write-time fence + model-mismatch fence
python -m pytest -q tests                 # offline wiring tests
```

No Docker? Set `VECTOR_BACKEND=qdrant-local` (embedded Qdrant on disk; stop the API before rebuilding) or `memory`.

## Corpora

| Corpus | Used for | Gold |
|---|---|---|
| Enginuity Bench Task 2: 12 figure pages, 15 parts-list tables (TSV + PNG), 60 Q&A | figures, tables, UI demo | unit-level: each question's figure and table(s) |
| ViDoRe v3 Industrial: TO 00-25-172CL-1, -3 and -5 (178 pages, routed by our own pipeline) | text questions + more figure/table | page-level qrels, English only, 48 questions |
| Enginuity Task 1 `data-7.pdf` (TM 55-2840-241-23P, 182 pages) | routing, OCR gate, table structure, distractors | none |

## Free-tier budget (50 requests/day)

| Step | Calls |
|---|---|
| `check_models` | 4 (figure answers share the vision slug and are not re-called) |
| `build_index`, first run | 12 captions + up to 3 OCR + about 9 embedding batches of 64 |
| Layer A, all 108 questions | 2 (batched; free on a re-run because query embeddings are cached) |
| Layer B, per sampled question | 1 generation + 1 judge |
| Each UI question | 1 to 2 (the query embedding is cached for repeated questions) |
