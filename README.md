# Maritime Regulations Copilot

A retrieval-augmented assistant that answers questions on maritime regulations and company
SMS procedures **only from loaded documents**, with an exact citation for every claim
(`[Source, Regulation/Article, page]`), and says "not found in the loaded documents" instead
of guessing.

> Status: Phase 5 (noon report extraction added). On a 55-question golden set: 44/44 answered questions cite the
> expected paragraph, 10/10 out-of-scope questions refused, 1 false refusal, and no claim judged
> unsupported. Single author, one run per configuration; limitations are in `RESULTS.md`.

## Loaded sources

| Source | Jurisdiction | Format | Version |
|---|---|---|---|
| FuelEU Maritime, Reg. (EU) 2023/1805 | EU | EUR-Lex XHTML | OJ L 234, 22.9.2023 |
| EU MRV, Reg. (EU) 2015/757 | EU | EUR-Lex XHTML | Consolidated 2025-01-01 |
| EU ETS Directive 2003/87/EC, Art. 3g-3gg | EU | EUR-Lex XHTML | Consolidated 2024-03-01 |
| 33 CFR 151, 160, 164 and 46 CFR 4 | US | eCFR XML | eCFR as of 2026-10-27 |
| ISM Code, Res. A.741(18) | IMO | PDF (OCR scan) | Original 1993 text |
| CII Guidelines G1, Res. MEPC.352(78) | IMO | PDF | Adopted 10 June 2022 |
| Kymata SMS (fictional company) | company | Markdown | Per-procedure revisions |

## Ingestion design

Every source is parsed into the same tree: document > path of headings > **unit** (the
smallest citable block: an Article, a CFR section, an ISM section, an SMS procedure section) >
labelled paragraphs, with page numbers where the source has pages. Chunks never cross a unit
boundary and always carry the unit label and heading path, so every chunk is citable on its own,
e.g. `[EU MRV, Article 2(1)-(1b)]` or `[ISM Code, Section 5 (5.1-5.2), p. 7]`.

Amendment information is kept as metadata: consolidated EUR-Lex markers become `amended_by`
per article, eCFR source notes become `history` per section, and the manifest lists known
amendments that are not part of the loaded text (e.g. for the ISM Code).

Known limitations of Phase 1:

- Formulae that EUR-Lex publishes as images are replaced by `[formula or image not extracted]`.
- The ISM Code PDF is an OCR scan, so some words contain recognition errors.
- HTML/XML sources have no page numbers; they are cited by Article/section and paragraph.
- Token counts are approximate (words + punctuation), not a specific model's tokenizer.

## Retrieval design

```
query ─┬─ BM25 (exact terms, identifiers) ──────┐
       │                                         ├─ RRF fusion ─ cross-encoder rerank ─ top k
       └─ multilingual embeddings (meaning) ────┘
          metadata filters (source, jurisdiction, ship type, as-of date) applied before ranking
```

- **BM25** finds exact identifiers ("Article 3gb", "§ 164.11", "BDN") but cannot match synonyms
  or Greek words against English text.
- **Dense embeddings** (`multilingual-e5-small`, CPU) match meaning across languages, but are
  weaker on exact identifiers.
- **Reciprocal Rank Fusion** combines the two rankings by position, so incomparable score scales
  need no normalisation.
- **Cross-encoder re-ranking** reads question and passage together; it is the most accurate step
  and the slowest, so it only scores the top fused candidates.
- At ~600 chunks, exact cosine search over a NumPy matrix is sub-millisecond, so no vector
  database is used; embeddings are cached on disk keyed by model and chunk content.

Development-set comparison of the four modes is in `RESULTS.md` (Phase 2).

## Answering design

```
question ─ (Greek? translate for BM25 + rerank) ─ retrieve top 5 ─ drop passages below the
relevance threshold ─ none left? → "not found" (no LLM call)
                    ─ LLM (structured JSON): claims + source ids + verbatim quote per claim
                    ─ code: render citations from metadata, verify every quote verbatim,
                            add amendment / date / company-document caveats from metadata
```

- The LLM never writes a citation string. It refers to passages by id (`S1`, `S2`), and the
  citation `[EU MRV, Article 2(1)-(1b)]` is rendered from chunk metadata, so it cannot be
  invented or mis-formatted.
- Each claim carries a quote that must appear verbatim (case/whitespace-insensitive) in a cited
  passage. Claims that fail are flagged, and an answer with no verified claim is marked
  `unverified` instead of being shown as an answer.
- "Not found" has two gates: a cross-encoder relevance threshold (no LLM call) and the model's
  own `not_found` status when the passages do not answer the question.
- Amendment, effective-date and "this is company policy, not law" caveats come from metadata,
  independent of what the model chose to mention.
- Passages are wrapped as data and the system prompt says to ignore instructions inside them
  (prompt-injection hygiene for uploaded company documents).
- Unit expansion (on by default) also passes the other chunks of each retrieved Article or
  section, within a token budget, so a hit on an Article's exceptions brings its main rule too.
- Provider is configurable: Claude API (default, `claude-opus-5-5`) or a local Ollama model.

## Noon report extraction

A noon report in any format (form, telex, free-text email) becomes validated JSON, and
deterministic checks flag what does not add up: speed vs distance and time, ROB continuity,
consumption vs the ship's curve, position jumps, time gaps, IMO check digit, missing and
impossible values. The LLM transcribes and is told never to correct a value; arithmetic is done
in code, so the same report always gets the same flags, each citing its procedure paragraph.

On 40 synthetic reports: 920/920 fields correct and 11/11 injected faults caught after extraction,
with no false alarms. The reports come from three templates by the same author, so this is not
evidence of accuracy on real reports (see `RESULTS.md`).

```bash
uv run marcopilot extract data/synthetic/noon_reports/sample_report.txt
```

## Copyright approach

This repository never contains third-party documents. It contains:

- `data/sources.yaml`: a manifest of freely available sources (EUR-Lex, US eCFR, public IMO
  resolutions) with URL, licence, version and effective date;
- a fetch script that downloads them to `data/raw/` on your machine (gitignored);
- synthetic data written for this project (`data/synthetic/`).

Licensed conventions you own (e.g. SOLAS, MARPOL) go in `data/private/` (gitignored) and are
processed by the same pipeline locally (see `docs/private_sources.example.yaml`). A global
`*.pdf` ignore rule is an extra safety net, and `tests/test_copyright_guard.py` fails if any
fetched, private or derived file is ever tracked by git.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then add your ANTHROPIC_API_KEY
uv run pytest
uv run marcopilot show-config
uv run marcopilot fetch        # download public sources into data/raw (gitignored)
uv run marcopilot ingest       # parse + chunk into data/processed/chunks.jsonl
uv run marcopilot show-chunk "eu_ets_maritime::art_3gb"
uv run marcopilot index        # embed all chunks once (~2-3 min on CPU, then cached)
uv run marcopilot search "minimum under keel clearance" --ship-type bulk_carrier
uv run marcopilot retrieval-check   # compare bm25 / dense / hybrid / hybrid_rerank
uv run marcopilot ask "Πόσο καιρό φυλάσσεται το Bunker Delivery Note;" --show-sources
```

## Roadmap

| Phase | Scope |
|---|---|
| 0 | Project setup, config, tests |
| 1 | Structure-preserving ingestion and chunking |
| 2 | Hybrid retrieval (BM25 + embeddings) with re-ranking and metadata filters |
| 3 | Grounded answering with verified citations (Claude API / Ollama) |
| 4 | Evaluation on a ~50-question golden set, logged in `RESULTS.md` |
| 5 | Noon report extraction into validated JSON with sanity checks |
| 6 | Streamlit app, architecture diagram, demo script |

## License

Code: MIT. Source documents keep their own licences (see `data/sources.yaml`).
