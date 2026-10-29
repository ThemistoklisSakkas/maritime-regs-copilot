"""Command-line entry point: `marcopilot <command>`.

Commands: show-config, fetch, ingest, show-chunk, index, search, retrieval-check.
Later phases add ask, eval and extract.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date

from marcopilot.config import load_config, load_secrets


def _show_config(_: argparse.Namespace) -> int:
    config = load_config()
    secrets = load_secrets()
    print(json.dumps(config.model_dump(mode="json"), indent=2))
    key_state = "set" if secrets.anthropic_api_key else "NOT set"
    print(f"ANTHROPIC_API_KEY: {key_state}")
    return 0


def _fetch(args: argparse.Namespace) -> int:
    from marcopilot.ingestion.fetch import fetch_sources
    from marcopilot.ingestion.manifest import load_all_sources

    config = load_config()
    specs = [s for s in load_all_sources(config) if not args.only or s.id in args.only]
    results = fetch_sources(specs, config.paths.raw_dir, force=args.force)
    for r in results:
        detail = r.error or f"{r.size:,} bytes"
        print(f"{r.status:<10} {r.source_id:<18} {detail}")
    return 1 if any(r.status == "failed" for r in results) else 0


def _ingest(_: argparse.Namespace) -> int:
    from marcopilot.ingestion.pipeline import run_ingest

    config = load_config()
    report = run_ingest(config)
    header = (
        f"{'document':<20}{'origin':<11}{'units':>6}{'chunks':>8}"
        f"{'tok min/med/max':>18}{'paged':>7}"
    )
    print(header)
    print("-" * len(header))
    for d in report.documents:
        tokens = f"{d.tokens_min}/{d.tokens_median}/{d.tokens_max}"
        print(f"{d.doc_id:<20}{d.origin:<11}{d.units:>6}{d.chunks:>8}{tokens:>18}{d.with_pages:>7}")
    print("-" * len(header))
    print(f"total chunks: {report.total_chunks}")
    for d in report.documents:
        for warning in d.warnings:
            print(f"WARNING {d.doc_id}: {warning}")
    if report.missing:
        print(f"NOT FOUND (run `marcopilot fetch`): {', '.join(report.missing)}")
    return 0


def _show_chunk(args: argparse.Namespace) -> int:
    from marcopilot.ingestion.pipeline import load_chunks

    config = load_config()
    matches = [c for c in load_chunks(config.paths.processed_dir) if args.query in c.chunk_id]
    for chunk in matches[: args.limit]:
        print("=" * 80)
        print(f"{chunk.chunk_id}  {chunk.citation}  ({chunk.n_tokens} tokens)")
        print(chunk.context_header)
        if chunk.amended_by:
            print(f"amended by: {', '.join(chunk.amended_by)}")
        print("-" * 80)
        print(chunk.text)
    if not matches:
        print(f"no chunk id contains {args.query!r}")
    return 0


def _index(_: argparse.Namespace) -> int:
    from marcopilot.retrieval.retriever import build_retriever

    config = load_config()
    retriever = build_retriever(config)
    started = time.perf_counter()
    retriever.search("index warm-up", mode="dense")
    print(
        f"dense index ready: {len(retriever.chunks)} chunks, "
        f"{config.retrieval.embedding_model}, {time.perf_counter() - started:.1f} s"
    )
    return 0


def _search(args: argparse.Namespace) -> int:
    from marcopilot.retrieval.filters import SearchFilters
    from marcopilot.retrieval.retriever import build_retriever

    config = load_config()
    filters = SearchFilters(
        doc_ids=args.source,
        jurisdictions=args.jurisdiction,
        ship_type=args.ship_type,
        as_of=date.fromisoformat(args.as_of) if args.as_of else None,
    )
    retriever = build_retriever(config)
    hits = retriever.search(args.query, mode=args.mode, filters=filters, top_k=args.k)
    for rank, hit in enumerate(hits, start=1):
        legs = f"bm25 #{hit.bm25_rank or '-'}, dense #{hit.dense_rank or '-'}"
        print(f"{rank}. {hit.chunk.citation}  score={hit.score:.3f}  ({legs})")
        print(f"   {hit.chunk.context_header}")
        print(f"   {hit.chunk.text[:220].replace(chr(10), ' ')}...")
    if not hits:
        print("no results (check the filters)")
    return 0


def _retrieval_check(args: argparse.Namespace) -> int:
    from marcopilot.retrieval.devcheck import evaluate, load_dev_queries
    from marcopilot.retrieval.retriever import build_retriever

    config = load_config()
    results = evaluate(build_retriever(config), load_dev_queries(), k=args.k)
    header = (
        f"{'mode':<15}{'lang':<6}{'n':>4}{'hit@1':>8}{f'hit@{args.k}':>8}"
        f"{'MRR':>7}{'s/query':>9}  misses"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.mode:<15}{r.lang:<6}{r.n:>4}{r.hit_at_1:>8.2f}{r.hit_at_k:>8.2f}"
            f"{r.mrr:>7.2f}{r.latency_s:>9.3f}  {' '.join(r.misses)}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    # Model download/cache noise from Hugging Face libraries is not useful on this CLI.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    parser = argparse.ArgumentParser(prog="marcopilot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("show-config", help="print effective settings").set_defaults(
        handler=_show_config
    )

    fetch = commands.add_parser("fetch", help="download public sources into data/raw")
    fetch.add_argument("--force", action="store_true", help="re-download existing files")
    fetch.add_argument("--only", nargs="+", metavar="ID", help="fetch only these source ids")
    fetch.set_defaults(handler=_fetch)

    commands.add_parser("ingest", help="parse and chunk all sources").set_defaults(handler=_ingest)

    show = commands.add_parser("show-chunk", help="print chunks whose id contains QUERY")
    show.add_argument("query", help="e.g. 'eu_fueleu::art_2' or 'SMS-OP-03'")
    show.add_argument("--limit", type=int, default=5)
    show.set_defaults(handler=_show_chunk)

    commands.add_parser("index", help="build the embedding cache for all chunks").set_defaults(
        handler=_index
    )

    search = commands.add_parser("search", help="retrieve the most relevant chunks")
    search.add_argument("query")
    search.add_argument("--mode", choices=["bm25", "dense", "hybrid", "hybrid_rerank"])
    search.add_argument("-k", type=int, default=5, help="number of results")
    search.add_argument("--source", nargs="+", metavar="DOC_ID", help="limit to these documents")
    search.add_argument("--jurisdiction", nargs="+", choices=["EU", "US", "IMO", "company"])
    search.add_argument("--ship-type", help="e.g. bulk_carrier, product_tanker, passenger")
    search.add_argument("--as-of", help="exclude texts applying after this date (YYYY-MM-DD)")
    search.set_defaults(handler=_search)

    check = commands.add_parser("retrieval-check", help="compare modes on the dev query set")
    check.add_argument("-k", type=int, default=5)
    check.set_defaults(handler=_retrieval_check)

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
