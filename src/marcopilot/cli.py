"""Command-line entry point: `marcopilot <command>`.

Commands: show-config, fetch, ingest, show-chunk. Later phases add ask, eval and extract.
"""

from __future__ import annotations

import argparse
import json
import sys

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


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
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

    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
