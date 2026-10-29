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
