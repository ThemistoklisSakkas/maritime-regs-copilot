# Maritime Regulations Copilot

A retrieval-augmented assistant that answers questions on maritime regulations and company
SMS procedures **only from loaded documents**, with an exact citation for every claim
(`[Source, Regulation/Article, page]`), and says "not found in the loaded documents" instead
of guessing.

> Status: Phase 0 (project setup). Architecture, results and limitations are added phase by phase.

## Copyright approach

This repository never contains third-party documents. It contains:

- `data/sources.yaml`: a manifest of freely available sources (EUR-Lex, US eCFR, public IMO
  resolutions) with URL, licence, version and effective date;
- a fetch script that downloads them to `data/raw/` on your machine (gitignored);
- synthetic data written for this project (`data/synthetic/`).

Licensed conventions you own (e.g. SOLAS, MARPOL) go in `data/private/` (gitignored) and are
processed by the same pipeline locally. A global `*.pdf` ignore rule is an extra safety net.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then add your ANTHROPIC_API_KEY
uv run pytest
uv run marcopilot show-config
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
