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

## Phase 3: Grounded answering

Model: `claude-opus-5-5` (effort `medium` for answers, `low` for query translation), server-side
refusal fallback enabled (`fallbacks: "default"`). Command: `uv run marcopilot ask "..."`.

### Relevance threshold calibration (dev set, no translation)

Top cross-encoder score per query, `uv run marcopilot retrieval-check --scores`:

| Query | In scope | Correct @1 | Top score |
|---|---|---|---:|
| d01 d10 d04 d06 d05 d07 d09 | yes | yes | 10.84 to 9.56 |
| d12 d03 d13 d02 d11 d14 | yes | yes | 8.42 to 4.57 |
| d17 | yes | **no** | 4.40 |
| o01 (SOLAS lifeboats) | **no** | - | 0.94 |
| d15 (Greek, UKC) | yes | yes | 0.90 |
| o05 (Greek, SOLAS lifeboats) | **no** | - | 0.66 |
| d16 (Greek, call the Master) | yes | yes | 0.48 |
| d08 (oxygen before entry) | yes | yes | 0.38 |
| o04 (ISPS level 2) | **no** | - | -0.46 |
| d18 (Greek, noon report checks) | yes | yes | -0.62 |
| o03 (IMDG), o06 (Greek, MLC rest), o02 (MLC rest) | **no** | - | -1.36 to -3.19 |

In-scope and out-of-scope queries overlap between about -0.6 and +0.9, so no threshold separates
them. Decision: `min_rerank_score = -1.0` keeps every in-scope dev query and stops 3 of 6
out-of-scope queries before any LLM call; the rest must be refused by the LLM ("not_found").
The asymmetry justifies a low threshold: a wrong refusal loses a correct answer, while a passed
out-of-scope query only costs one LLM call that should end in "not found".

### Live answers (2026-10-29)

Model `claude-opus-5-5`, effort `medium`. Latency is wall-clock for the whole CLI command,
including loading both local models (cold start) and the translation call.

| Question | Expected behaviour | Status | Claims verified | Tokens in / out | Cost | Latency |
|---|---|---|---:|---|---:|---:|
| "Πόσο καιρό φυλάσσεται το Bunker Delivery Note;" | answer from SMS-OP-03 §5, in Greek | answered | 3/3 | 3 624 / 1 276 | $0.040 | 51 s |
| "Does the EU MRV Regulation apply to a 3000 GT general cargo ship?" | yes from 2025, Art. 2(1a), amendment caveat | answered | 3/3 | 4 647 / 707 | $0.033 | 55 s |
| "Πόσες σωσίβιες λέμβους ... SOLAS;" (out of scope) | refuse | not_found | - | 3 005 / 344 | $0.019 | 43 s |
| "Σε ποια πλοία εφαρμόζεται ο FuelEU Maritime;" (run 1) | Art. 2(1): above 5 000 GT | **partial** | 5/5 | 5 169 / 2 385 | $0.068 | 65 s |
| same question (run 2) | | **partial** | 5/5 | 5 169 / 1 997 | $0.061 | 64 s |

Observations:

- All 16 claims across the five answers cite a passage that was actually provided and quote it
  verbatim (code-verified). No invented citations.
- The out-of-scope SOLAS question passed the relevance threshold (it shares vocabulary with an
  AIS / navigation-equipment passage) and was refused by the model, which named what the
  passages do cover. This is the second gate working as designed.
- The BDN answer combined the company procedure (3 years on board) with EU MRV Annex I (the
  MARPOL Annex VI 3-year rule) and FuelEU Art. 7 (5-year company record keeping), and labelled
  which is company policy and which is regulation.
- **Finding: unit-level retrieval hits can hide a missing paragraph.** The FuelEU scope question
  retrieved Article 2 paragraphs (6)-(7) (exclusions) but not paragraph (1) (the 5 000 GT
  threshold), which lives in a different chunk of the same article. The model answered
  "partial" and stated that Art. 2(1) and the exact threshold were missing, instead of filling
  the gap from its own knowledge. Grounding held; recall did not. The dev metric counted this
  as a hit because it scores at unit (Article) level. Phase 4 will (a) score retrieval at
  paragraph level for the golden set and (b) compare a "unit expansion" configuration that
  also passes the sibling chunks of a retrieved article.
- The same question asked twice produced the same status and verified citations but a
  different selection of claims: answers are not deterministic (sampling parameters cannot be
  set on this model). Phase 4 metrics should be read with that variance in mind.
- Caveats are partly duplicated (model caveat in Greek plus metadata caveat in English for the
  same fact), and metadata caveats are always in English.
- Latency of 43-65 s per question is too slow for interactive use. It includes cold-loading two
  local models in every CLI call, a translation call, ~3.5 s of CPU re-ranking and the answer
  call (adaptive thinking). To be broken down by component in Phase 4; levers are lower effort,
  a smaller model, streaming, and keeping models loaded in the Streamlit app.

### Retrieval with query translation (dev set)

`uv run marcopilot retrieval-check --translate` (Greek queries translated with effort `low`):

| Mode | Lang | hit@1 | hit@5 | MRR | Change vs. no translation |
|---|---|---:|---:|---:|---|
| bm25 | el | 1.00 | 1.00 | 1.00 | hit@5 0.33 -> 1.00 |
| bm25 | all | 0.83 | 0.94 | 0.87 | hit@5 0.72 -> 0.94 |
| dense | el | 0.67 | 0.67 | 0.67 | unchanged (uses original query by design) |
| hybrid | el | 0.67 | 0.67 | 0.67 | unchanged |
| hybrid_rerank | all | 1.00 | 1.00 | 1.00 | hit@5 0.94 -> 1.00 (d17 fixed) |

Translation makes BM25 work for Greek questions and fixes d17 for the full pipeline. Plain
hybrid does not improve for Greek because fusion still mixes in the weaker dense ranking;
the cross-encoder, which now reads the English query, is what recovers the right passage.
A perfect score on 18 queries written during development is not a quality claim, and d17
shows that a unit-level "hit" can still miss the paragraph that holds the answer.

## Phase 4: Evaluation on the golden set

Golden set: `data/eval/golden_set.yaml`, 55 questions (45 answerable, 10 out of scope; 5 roles;
15 Greek). Expected evidence is given at paragraph level and was checked against the source
texts, not against retrieval output (`tests/test_evaluation.py` verifies every expected
paragraph exists). Limitation: written by the same author as the system, so wording may lean
towards the documents' own terms.

Configurations (overrides on `config/settings.yaml`):

| Name | Change |
|---|---|
| `baseline` | hybrid BM25 + dense, RRF, cross-encoder rerank top 20, top 5, threshold -1.0 |
| `expand` | baseline + unit expansion (sibling chunks of retrieved Articles, budget 3 000 tokens) |
| `no_rerank` | hybrid BM25 + dense with RRF only (no cross-encoder, so no relevance threshold) |

### Retrieval level (2026-10-30, `uv run marcopilot eval-retrieval`)

Greek questions translated once with `effort: low` and cached.

| Config | n | Unit hit@5 | Para hit@5 | Para in LLM context | Para MRR | Mean context tokens | OOS blocked by threshold | Answerable blocked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 45 | 1.00 | 1.00 | 0.98 | 0.97 | 995 | 0.50 | 0.00 |
| expand | 45 | 1.00 | 1.00 | 0.98 | 0.97 | 1 629 | 0.50 | 0.00 |
| no_rerank | 45 | 0.98 | 0.96 | 0.96 | 0.86 | 1 067 | 0.00 | 0.00 |

Observations:

- With translation and re-ranking, the paragraph holding the answer is in the top 5 for all 45
  answerable questions, at rank 1 for 43 (g20 at rank 2, g43 at rank 3). This is higher than the
  dev set suggested, which is consistent with the author-bias limitation above: treat it as an
  upper bound until questions written by other people are added.
- Unit expansion gives no retrieval gain on this set (the right paragraph is already retrieved)
  and costs +64 % context tokens. Whether the extra context improves answers is measured at
  answer level below.
- Without the cross-encoder, paragraph MRR drops from 0.97 to 0.86 and there is no relevance
  score to gate on, so no out-of-scope question is stopped before the LLM (vs. 5 of 10).
- The threshold cost one answerable question: for g43 (noon report speed tolerance) the right
  chunk was retrieved at rank 3 but scored -1.34, below the -1.0 cut, so the LLM never saw it.
  This confirms the overlap found in the Phase 3 calibration; the threshold is kept, and the
  answer-level run shows what this costs.

### Answer level

Run on 2026-10-30, `uv run marcopilot eval`: 55 questions, `claude-opus-5-5`, effort `medium`,
judge on, one run per configuration. Answers vary between runs (Phase 3), so differences of one
question are noise. In the `expand` run 4 out-of-scope questions (g48, g49, g50, g55) failed
with `APITimeoutError`. These were connection failures, not refusal failures. They were re-run
the same day (`eval --configs expand --ids g48 g49 g50 g55`, $0.07) and all four were refused
correctly; the expand refusal, cost and token rows below include what is noted in each cell.

| Metric | baseline | expand |
|---|---:|---:|
| Paragraph in top 5 retrieved | 45/45 | 45/45 |
| Answered or partial (answerable) | 44/45 | 44/45 |
| False refusals (answerable) | 1/45 (g43) | 1/45 (g43) |
| Correct refusals (out of scope) | 10/10 | 10/10 (6 + 4 re-run) |
| Answered an out-of-scope question | 0 | 0 |
| Citation accuracy (answered: cites the expected paragraph) | 44/44 | 44/44 |
| Key fact recall | 0.97 | 0.97 |
| Quotes verified verbatim, valid source ids | 202/202 | 213/213 |
| Judge: supported | 186/202 (0.92) | 198/213 (0.93) |
| Judge: partially supported | 16/202 (0.08) | 15/213 (0.07) |
| Judge: not supported | 0/202 | 0/213 |
| Metadata flags present | 15/15 | 15/15 |
| Input / output tokens (main run) | 184 041 / 41 738 | 252 479 / 43 236 |
| Cost including judge | $2.60 | $3.03 (with re-run) |
| Mean latency per question | 13.9 s | 15.2 s |
| Mean LLM answer time | 8.2 s | 11.3 s |
| Mean retrieval time (CPU) | 6.4 s | 5.0 s |

Reading of the comparison: on the golden set, expansion used 37 % more input tokens with no
measurable quality gain, and no measurable harm. But the golden set did not reproduce the failure
expansion was built for: the Greek FuelEU scope question lost Art. 2(1), while g01 asks it in
English and retrieves that paragraph directly.

Targeted check of that failure (dev question d17, one run, $0.07):

| "Σε ποια πλοία εφαρμόζεται ο κανονισμός FuelEU Maritime;" | Status | Art. 2(1) in context | 5 000 GT stated | Claims verified | Input tokens |
|---|---|---:|---:|---:|---:|
| baseline (Phase 3, 2 runs) | partial | no | no | 5/5 | 5 169 |
| expand | answered | yes | yes | 6/6 | 8 535 |

Decision (2026-10-30): **`expand_units: true` is the new default.** The golden set measured a
cost (37 % more input tokens, about 14 % total cost, about 1.3 s per question) and no harm, and
the targeted check fixed a real failure of the worst kind: answering from an Article's
exceptions while missing its main rule. The evidence is one question in one run, not a
golden-set gain. The golden-set numbers above were measured per named configuration and are
unchanged; `ask --no-expand` gives the former behaviour.

Observations:

- **Refusals.** 5 of 10 out-of-scope questions were stopped by the relevance threshold at no LLM
  cost; the model refused the other 5. None was answered.
- **g43, the one false refusal.** The threshold removed the correct passage (score -1.34). The
  model then said "not found" and explicitly declined to reuse a 0.5 knot figure from a
  charter party procedure that was about something else. The answer was lost, but nothing false
  was stated. The threshold is left at -1.0: changing it because of a golden-set question would
  be tuning on the test.
- **Partial answers can be correct behaviour.** g36 gave the company's 12-month sample rule and
  said the MARPOL requirement itself is not in the loaded documents.
- **"Partially supported" needs care.** The judge sees only passage text, so it may mark details
  taken from source metadata (e.g. the resolution number in g33's first claim) as unsupported.
  Judge reasons were not stored in this run, so these 16 labels are unexplained; the runner now
  stores them.
- **Hallucination 0/202 is a measurement, not a proof.** The judge belongs to the same model
  family as the answerer, and it ran once per answer.
- **Key facts** match on substrings, which is weak for single digits. Six such answers were read
  by hand (g24, g27, g38, g40, g41, g44) and were correct.
- **Latency.** The 43-65 s seen in Phase 3 was mostly model loading: after the first question
  (49 s), a question takes about 13 s (~8 s LLM, ~5 s retrieval). That is before the judge.
- Total cost of the evaluation: $5.62 including the re-run (estimate was $7.70).

Limitations of this evaluation: single author for the questions and the system; one run per
configuration; 55 questions give wide uncertainty (one question is about 2 % of the answerable
set); expected evidence checks that the right paragraph is cited, not that the whole answer is
complete; the out-of-scope set is small.

## Phase 5: Noon report extraction

Dataset: `data/synthetic/noon_reports/dataset.jsonl`, 40 synthetic reports (8 series of 5, three
fictional ships), seeded and reproducible (`marcopilot noon-generate`). Styles: labelled form,
telex block, free-text email with decimal commas and dot thousands. 11 faults are injected by an
explicit plan (speed vs distance, ROB jump, position typo, missing wind, consumption, IMO digit,
wrong date). Two traps must raise no action flag: a bunkering and explained high consumption.

### Sanity rules alone (no LLM), 2026-10-30

`uv run marcopilot noon-check`: rules run on the ground truth.

| Faults caught | False alarms | Clean reports flagged |
|---:|---:|---:|
| 11/11 | 0 | 0/29 |

This tests that the rules work, and nothing more: the same author wrote the faults and the
rules, so a perfect score is expected. Real reports will have faults nobody planned for.

### Extraction with the LLM

Run on 2026-10-30, `uv run marcopilot extract-eval`, `claude-opus-5-5`, effort `low`. Each report
is checked against the previous EXTRACTED report, so an extraction error can create or hide a flag.

| Metric | Result |
|---|---:|
| Fields correct | 920/920 |
| Reports with every field correct | 40/40 |
| Failed extractions | 0 |
| Form / telex / free-text email | 345/345, 345/345, 230/230 |
| Injected faults caught after extraction | 11/11 |
| False alarms | 0 (0/29 clean reports flagged) |
| Cost | $0.625 ($0.016 per report) |

What this shows: the model transcribed wrong values as written instead of repairing them (all 11
faults survived extraction), left unstated fields null, and handled decimal commas, dot
thousands, time zones and telex date stamps on this data.

What it does not show. A perfect score on synthetic data is a sign that the test is easy, not
that the problem is solved:

- All 40 reports come from three templates written by the author of the system, with the same
  field order in every report of a style. Real reports vary by master, ship and company.
- No typos, ambiguous abbreviations, mixed units, forwarded email threads or attachments.
- `remarks` is scored for presence only, not content. Numeric fields allow a 0.05 tolerance.
- Local "noon" drifts within a series because time zone changes are not simulated.
- One run only. The 11 faults are the fault types the rules were written for.

The next meaningful measurement is on real, anonymised noon reports; none were available.


## Phase 6: App

Streamlit app with Ask, Document library and Noon reports tabs (`app/streamlit_app.py`).

Verified on 2026-10-30, without API calls: all three tabs render with no console errors in a
browser, the free noon report check shows the injected fault, and automated UI tests cover
start-up, the library, the free check and rendering of an answer with citations from a stored
result. AI extraction through the UI was run live on sample s0r1 ($0.016): the speed fault
was flagged and the position and UTC time were checked by hand. Live Ask through the UI was
confirmed by the user the same day. Search models load once
per app session, so the cold start seen in the CLI applies only to the first question.
