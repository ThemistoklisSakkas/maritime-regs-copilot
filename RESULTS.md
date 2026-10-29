# Results

Every metric from every phase is logged here with its date, configuration and command,
so the numbers can be reproduced. Nothing is removed; superseded runs stay for comparison.

## Phase 0: Setup

| Date | Check | Result |
|---|---|---|
| 2026-10-29 | `uv run pytest -v` | 8 passed (1.71 s) |
| 2026-10-29 | `uv run ruff check .` / `ruff format --check .` | clean |
| 2026-10-29 | `uv run marcopilot show-config` | settings load and validate; paths resolved to project root |

Environment: Windows 11, i5-1135G7, 8 GB RAM, no CUDA GPU, Python 3.12.14 (uv).

## Phase 1: Ingestion

Run on 2026-10-29. Config: `chunking.max_tokens = 400`, `chunking.overlap_tokens = 50`
(approximate tokens = words + punctuation). Commands: `uv run pytest`, `uv run marcopilot fetch`,
`uv run marcopilot ingest`.

| Check | Result |
|---|---|
| Tests | 49 passed (8.24 s) |
| Public sources fetched | 9 of 9 (SHA-256 recorded in `data/raw/fetch_log.json`) |
| Documents parsed | 19 (9 public + 10 synthetic SMS procedures) |
| Citable units | 382 (330 public + 52 synthetic) |
| Chunks | 593 |
| Chunks above token budget | 0 (max 400) |
| Chunks with page numbers | 26 (all PDF chunks; HTML/XML sources have no pages) |

| Document | Units | Chunks | Tokens min / median / max |
|---|---:|---:|---|
| FuelEU Maritime (EU) 2023/1805 | 37 | 75 | 48 / 306 / 399 |
| EU MRV (EU) 2015/757, consolidated 2025-01-01 | 31 | 65 | 11 / 303 / 400 |
| EU ETS Directive, Art. 3g-3gg | 8 | 12 | 52 / 211 / 399 |
| 33 CFR 151 | 91 | 162 | 25 / 307 / 400 |
| 33 CFR 160 | 29 | 43 | 21 / 187 / 400 |
| 33 CFR 164 | 29 | 70 | 28 / 354 / 400 |
| 46 CFR 4 | 85 | 88 | 15 / 77 / 379 |
| ISM Code A.741(18) | 14 | 18 | 8 / 147 / 400 |
| CII Guidelines G1, MEPC.352(78) | 6 | 8 | 57 / 217 / 400 |
| Kymata SMS (10 procedures) | 52 | 52 | 16 / 73 / 152 |

Observations:

- Chunk sizes are uneven by design (one unit never spans two chunks): 46 CFR 4 has many short
  sections (median 77 tokens), while FuelEU articles are long (median 306). The effect of very
  short chunks on retrieval will be measured in Phase 4.
- Manual spot checks: EU ETS Art. 3gb (phase-in 40/70/100 %) is a single complete chunk; MRV
  Art. 2 carries `amended_by: Regulation (EU) 2023/957`; ISM Section 5 is cited as
  `[ISM Code, Section 5 (5.1-5.2), p. 7]`.
- Known defects: OCR errors in the ISM Code text (e.g. "an\l" for "and"); EUR-Lex formulae
  published as images are replaced by `[formula or image not extracted]`.

## Phase 2: Retrieval (development set)

Run on 2026-10-29, CPU only (i5-1135G7, 8 GB RAM). Command: `uv run marcopilot retrieval-check`.

Configuration: embeddings `intfloat/multilingual-e5-small` (384-dim), reranker
`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, 50 candidates per retriever, RRF k = 60,
rerank top 20, top k = 5. Building the embedding index for 593 chunks: 49-150 s depending on
machine load (one-off, cached). The metrics below were reproduced identically on a second run.

> These numbers come from an 18-query **development** set (12 English, 6 Greek) written while
> building retrieval. They are useful for comparing modes, not as a final quality claim.
> With 18 queries one query is 0.06 of a metric. The independent golden set is in Phase 4.

| Mode | Lang | n | hit@1 | hit@5 | MRR | s/query | Misses |
|---|---|---:|---:|---:|---:|---:|---|
| bm25 | all | 18 | 0.56 | 0.72 | 0.61 | 0.002 | d11 d15 d16 d17 d18 |
| bm25 | el | 6 | 0.17 | 0.33 | 0.22 | 0.002 | d15 d16 d17 d18 |
| bm25 | en | 12 | 0.75 | 0.92 | 0.80 | 0.002 | d11 |
| dense | all | 18 | 0.56 | 0.78 | 0.65 | 0.037 | d02 d09 d17 d18 |
| dense | el | 6 | 0.67 | 0.67 | 0.67 | 0.037 | d17 d18 |
| dense | en | 12 | 0.50 | 0.83 | 0.64 | 0.037 | d02 d09 |
| hybrid | all | 18 | 0.72 | 0.83 | 0.77 | 0.033 | d09 d17 d18 |
| hybrid | el | 6 | 0.67 | 0.67 | 0.67 | 0.033 | d17 d18 |
| hybrid | en | 12 | 0.75 | 0.92 | 0.82 | 0.033 | d09 |
| hybrid_rerank | all | 18 | 0.94 | 0.94 | 0.94 | 3.768 | d17 |
| hybrid_rerank | el | 6 | 0.83 | 0.83 | 0.83 | 3.768 | d17 |
| hybrid_rerank | en | 12 | 1.00 | 1.00 | 1.00 | 3.768 | |

Rerank depth (hybrid_rerank, all 18 queries):

| rerank_top_n | hit@1 | hit@5 | MRR | s/query | Misses |
|---:|---:|---:|---:|---:|---|
| 10 | 0.89 | 0.89 | 0.89 | 1.79 | d17 d18 |
| 20 (default) | 0.94 | 0.94 | 0.94 | 3.45 | d17 |
| 30 | 1.00 | 1.00 | 1.00 | 5.10 | |

Observations:

- BM25 is strong on English queries with exact terms (0.92 hit@5) but nearly blind to Greek
  (0.33): it can only match the Latin-script words and numbers inside a Greek question.
- Dense retrieval carries the Greek queries (0.67) but is weaker than BM25 on English queries
  that hinge on exact wording (misses FuelEU scope and the 46 CFR casualty notice).
- Hybrid (RRF) is at least as good as the better single retriever in every slice, at no extra
  latency. The two retrievers fail on different queries, which is why fusion helps.
- The cross-encoder gives the largest gain (+0.22 hit@1 over hybrid) but costs ~3.5 s per query
  on CPU, roughly linear in the number of candidates it scores.
- d17 (Greek, "which ships does FuelEU apply to") fails because its only Latin-script term,
  "FuelEU Maritime", appears in the header of every FuelEU chunk, and the dense scores of all
  FuelEU articles are nearly equal (0.856-0.859). Planned fix: translate non-English queries
  for the BM25 leg once an LLM is available (Phase 3). Raising rerank_top_n to 30 also fixes it,
  but choosing a parameter on one dev query would be overfitting; decided in Phase 4.
