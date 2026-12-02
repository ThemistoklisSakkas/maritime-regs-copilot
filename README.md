# Maritime Regulations Copilot

A retrieval-augmented assistant that answers questions on maritime regulations and company
SMS procedures **only from loaded documents**, with an exact citation for every claim
(`[Source (edition), Regulation/Article, page]`, e.g. `[SMS-OP-03 (Rev. 4, 2025-09-15), §5 (5.1-5.5)]`), and says "not found in the loaded documents" instead
of guessing.

It also turns noon reports into validated JSON and flags the ones that do not add up. Built as a
portfolio project for shipping digitalization, to the standard a technical or HSQE department
would want to check: every answer can be traced to a paragraph, and every number below can be
reproduced from this repository.

**A demonstration, not an operational tool.** The company in it is fictional, the ISM Code
loaded is the original 1993 text, and SOLAS, MARPOL and other licensed conventions are not
included. Always read the regulation itself.

## Demo

[![2-minute demo of the Maritime Regulations Copilot](https://img.youtube.com/vi/DAPOTvU7jEA/hqdefault.jpg)](https://youtu.be/DAPOTvU7jEA)

**[Watch the 2-minute demo](https://youtu.be/DAPOTvU7jEA)**: a Greek question answered from English
sources with the exact passage highlighted, an EU MRV answer with amendment warnings, SOLAS
correctly refused as "not found", a noon report flagged by the speed/distance check, and the
evaluation results. English narration with English and Greek subtitles. The narration is an AI
voice and the intro and closing footage is AI-generated; everything in between is a screen
recording of the app.

## Results

| Measured on a 55-question golden set (45 answerable, 10 out of scope, English and Greek) | |
|---|---:|
| Answer paragraph retrieved in the top 5 | 45/45 |
| Answered questions citing the expected paragraph | 44/44 |
| Out-of-scope questions correctly refused | 10/10 |
| Answerable questions wrongly refused | 1/45 |
| Quotes found verbatim in the cited passage | 202/202 |
| Claims the judge found unsupported | 0/202 (8 % partially supported) |
| Cost and latency per question | ~$0.05, ~13 s after models load |

| Measured on 40 synthetic noon reports (form, telex, free-text email) | |
|---|---:|
| Fields extracted correctly | 920/920 |
| Injected faults flagged after extraction | 11/11 |
| False alarms on clean reports | 0/29 |

**Read these with the limitations below.** The questions and the reports were written by the
author of the system, there was one run per configuration, and no real user or real noon report
was involved. Treat them as an upper bound. All numbers, configurations and the reasoning behind
each decision are in [`RESULTS.md`](RESULTS.md).

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (offline)"]
        M[sources.yaml manifest] --> F[Fetch + SHA-256 log]
        F --> P[Parsers: EUR-Lex, eCFR, PDF, SMS]
        L[Licensed PDFs, local only] --> P
        P --> C[Structure-aware chunks with citation metadata]
        C --> I[BM25 index + cached embeddings]
    end

    subgraph Answering["Answering (per question)"]
        Q[Question, English or Greek] --> T[Translate for keyword search]
        T --> R[Hybrid search + RRF + filters]
        I --> R
        R --> X[Cross-encoder re-rank]
        X --> G{Any relevant passage?}
        G -- no --> NF[Not found, no LLM call]
        G -- yes --> E[Add sibling chunks of each Article]
        E --> LLM[Claude: claims, source ids, verbatim quotes]
        LLM --> V[Code: render citations, verify quotes, add caveats]
        V --> A[Answer with clickable sources]
    end

    subgraph Noon["Noon reports"]
        NR[Report text] --> NL[Claude: transcribe, never correct]
        NL --> J[Validated JSON]
        J --> CK[Code: arithmetic and physics checks]
        CK --> FL[Flags for a person to review]
    end
```

The rule throughout: **the LLM does what needs interpretation, the code does whatever can be
checked.** The model never writes a citation string, never does the arithmetic on a noon report,
and never decides alone whether a caveat is shown.

## App

```bash
uv run streamlit run app/streamlit_app.py
```

- **Ask:** chat in English or Greek, with each citation expanding to its source passage and the
  quoted sentence highlighted. Filters for jurisdiction, ship type and date.
- **Document library:** what is loaded, its version, amendments and licence, with a browser for
  every Article and section.
- **Noon reports:** paste or pick a report, extract it, and see flags next to the JSON.

## Limitations

- **Evaluation:** one author for questions and system; one run per configuration although answers
  vary between runs; 55 questions leave wide uncertainty; the judge is the same model family as
  the answerer. No real users.
- **Coverage:** no SOLAS, MARPOL, STCW or MLC. EU ETS is limited to Art. 3g-3gg. FuelEU is the
  original OJ text, without the corrigendum.
- **Currency:** the ISM Code is the 1993 text and later amendments are only listed as metadata.
  Nothing updates sources automatically, and `effective_date` records when a loaded text applies
  from, not when it was superseded. Article-level dates (e.g. FuelEU Art. 8-9) are not modelled.
- **Extraction quality:** formulae published as images are missing, and OCR errors remain in the
  ISM text.
- **Retrieval:** the relevance threshold cannot fully separate in-scope from out-of-scope
  questions and cost one correct answer (g43). Unit expansion rests on one targeted check.
- **Noon reports:** synthetic reports from three templates only; no typos, attachments or mixed
  units; rules cover the fault types they were written for.
- **Language:** the UI, the metadata caveats and the quotes are in English even for Greek
  questions; some caveats can appear twice.
- **Not production software:** no authentication, usage logging or monitoring. The app binds to
  localhost because it spends API credit. Company documents sent to a cloud API raise a data
  residency question that must be answered first. The Ollama provider is implemented and unit
  tested but was never run against a live model.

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

HTML/XML sources have no page numbers, so they are cited by Article or section and paragraph.
Formulae that EUR-Lex publishes as images are replaced by `[formula or image not extracted]`.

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
uv run marcopilot eval-retrieval    # golden set, retrieval only
uv run marcopilot eval              # golden set, end to end (paid API, asks first)
uv run marcopilot extract-eval      # noon report accuracy (paid API, asks first)
uv run streamlit run app/streamlit_app.py
```

Answers use `claude-opus-5-5` by default; the model, effort and thresholds are in
`config/settings.yaml`. The 2-minute demo script is in [`docs/demo_script.md`](docs/demo_script.md).

## License

Code: MIT. Source documents keep their own licences (see `data/sources.yaml`).
