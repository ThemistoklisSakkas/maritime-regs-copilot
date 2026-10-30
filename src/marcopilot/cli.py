"""Command-line entry point: `marcopilot <command>`.

Commands: show-config, fetch, ingest, show-chunk, index, search, retrieval-check, ask,
eval-retrieval, eval, noon-generate, noon-check, extract, extract-eval.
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


def _filters(args: argparse.Namespace):
    from marcopilot.retrieval.filters import SearchFilters

    return SearchFilters(
        doc_ids=args.source,
        jurisdictions=args.jurisdiction,
        ship_type=args.ship_type,
        as_of=date.fromisoformat(args.as_of) if args.as_of else None,
    )


def _add_filter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", nargs="+", metavar="DOC_ID", help="limit to these documents")
    parser.add_argument("--jurisdiction", nargs="+", choices=["EU", "US", "IMO", "company"])
    parser.add_argument("--ship-type", help="e.g. bulk_carrier, product_tanker, passenger")
    parser.add_argument("--as-of", help="exclude texts applying after this date (YYYY-MM-DD)")


def _ask(args: argparse.Namespace) -> int:
    from marcopilot.answering.answer import Answerer
    from marcopilot.answering.llm import build_provider, cost_usd
    from marcopilot.evaluation.runner import CONFIGS, apply_overrides
    from marcopilot.retrieval.retriever import build_retriever

    config = load_config()
    if args.no_expand:
        config = apply_overrides(config, CONFIGS["baseline"])
    provider = build_provider(config.llm, load_secrets())
    answerer = Answerer(build_retriever(config), provider, config.answering, config.llm)
    result = answerer.answer(args.question, filters=_filters(args))

    print(result.render())
    print("\n" + "-" * 80)
    print(f"status: {result.status}   model: {result.model or '-'}   {result.latency_s:.1f} s")
    if result.translated_query:
        print(f"search query (translated): {result.translated_query}")
    print(
        f"tokens: {result.usage.input_tokens} in / {result.usage.output_tokens} out   "
        f"cost: ${cost_usd(result.usage, config.llm):.4f}"
    )
    if result.claims:
        verified = sum(c.quote_verified and c.sources_valid for c in result.claims)
        print(f"claims verified against sources: {verified}/{len(result.claims)}")
    if args.show_sources:
        print("\nSources given to the model:")
        for n, hit in enumerate(result.sources, start=1):
            print(f"  S{n} {hit.chunk.citation}  rerank={hit.score:.2f}")
    return 0


def _search(args: argparse.Namespace) -> int:
    from marcopilot.retrieval.retriever import build_retriever

    config = load_config()
    retriever = build_retriever(config)
    hits = retriever.search(args.query, mode=args.mode, filters=_filters(args), top_k=args.k)
    for rank, hit in enumerate(hits, start=1):
        legs = f"bm25 #{hit.bm25_rank or '-'}, dense #{hit.dense_rank or '-'}"
        print(f"{rank}. {hit.chunk.citation}  score={hit.score:.3f}  ({legs})")
        print(f"   {hit.chunk.context_header}")
        print(f"   {hit.chunk.text[:220].replace(chr(10), ' ')}...")
    if not hits:
        print("no results (check the filters)")
    return 0


def _confirm() -> bool:
    """Yes in Latin or Greek: the Y key on a Greek keyboard types the letter upsilon."""
    return input("Proceed? [y/N] ").strip().lower() in {"y", "yes", "υ", "ν", "ναι"}


def _eval_setup(config, need_provider: bool):
    from marcopilot.answering.llm import LLMError, build_provider
    from marcopilot.evaluation.runner import EvalSetup, TranslationCache
    from marcopilot.ingestion.pipeline import load_chunks

    try:
        provider = build_provider(config.llm, load_secrets())
    except LLMError:
        if need_provider:
            raise
        provider = None  # retrieval-only: Greek questions run untranslated
    cache = TranslationCache(
        config.paths.processed_dir / "eval_translations.json",
        provider,
        config.llm.translation_effort,
    )
    return EvalSetup(config, load_chunks(config.paths.processed_dir), provider), cache


def _eval_retrieval(args: argparse.Namespace) -> int:
    from marcopilot.evaluation.golden import load_golden_set
    from marcopilot.evaluation.runner import retrieval_eval

    config = load_config()
    setup, cache = _eval_setup(config, need_provider=False)
    if setup.provider is None:
        print("note: no API key, Greek questions are searched untranslated")
    rows = retrieval_eval(setup, args.configs, load_golden_set(), cache)
    header = (
        f"{'config':<11}{'n':>4}{'unit@5':>8}{'para@5':>8}{'para in ctx':>12}{'para MRR':>10}"
        f"{'ctx tokens':>11}{'gate: OOS':>10}{'gate: in':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.config:<11}{r.n:>4}{r.unit_hit:>8.2f}{r.para_hit:>8.2f}{r.para_in_context:>12.2f}"
            f"{r.para_mrr:>10.2f}{r.mean_context_tokens:>11.0f}"
            f"{r.gate_blocks_unanswerable:>10.2f}{r.gate_blocks_answerable:>9.2f}"
        )
    return 0


def _eval(args: argparse.Namespace) -> int:
    from marcopilot.evaluation.golden import load_golden_set
    from marcopilot.evaluation.runner import answer_eval, estimate_cost, save_run, summarize

    config = load_config()
    questions = load_golden_set()
    if args.ids:
        questions = [q for q in questions if q.id in args.ids]
    if args.limit:
        questions = questions[: args.limit]
    estimate = estimate_cost(len(questions), len(args.configs), not args.no_judge)
    print(
        f"{len(questions)} questions x {len(args.configs)} configs "
        f"({', '.join(args.configs)}), judge {'off' if args.no_judge else 'on'}: "
        f"estimated cost ~${estimate:.2f}"
    )
    if not args.yes and not _confirm():
        print("cancelled")
        return 1
    setup, cache = _eval_setup(config, need_provider=True)
    records, summaries = [], {}
    for name in args.configs:
        config_records = answer_eval(setup, name, questions, cache, judge=not args.no_judge)
        records += config_records
        summaries[name] = summarize(config_records)
    run_dir = save_run(config.paths.processed_dir, records, summaries)

    names = list(summaries)
    print("\n" + f"{'metric':<26}" + "".join(f"{n:>12}" for n in names))
    print("-" * (26 + 12 * len(names)))
    for metric in summaries[names[0]]:
        values = "".join(f"{summaries[n][metric]:>12.3f}" for n in names)
        print(f"{metric:<26}{values}")
    print(f"\nper-question records: {run_dir}")
    return 0


def _noon_generate(_: argparse.Namespace) -> int:
    from marcopilot.extraction.generator import DATASET, write_dataset

    print(f"{write_dataset()} reports written to {DATASET}")
    return 0


def _print_flag_score(score) -> None:
    print(
        f"flags: caught {score.true_positive}/{score.true_positive + score.false_negative} "
        f"injected faults, {score.false_positive} false alarms "
        f"({score.clean_reports_flagged}/{score.clean_reports} clean reports flagged), "
        f"precision {score.precision:.2f}, recall {score.recall:.2f}"
    )
    if score.missed:
        print(f"  missed: {', '.join(score.missed)}")
    if score.spurious:
        print(f"  false alarms: {', '.join(score.spurious)}")


def _noon_check(_: argparse.Namespace) -> int:
    from marcopilot.extraction.evaluate import check_truth, score_flags
    from marcopilot.extraction.generator import load_dataset
    from marcopilot.extraction.schema import load_vessels

    rows = load_dataset()
    print(f"sanity rules on ground truth, {len(rows)} reports (no LLM):")
    _print_flag_score(
        score_flags(rows, check_truth(rows, load_vessels(), load_config().extraction))
    )
    return 0


def _extract(args: argparse.Namespace) -> int:
    from pathlib import Path

    from marcopilot.answering.llm import build_provider, cost_usd
    from marcopilot.extraction.extractor import extract_report
    from marcopilot.extraction.schema import NoonReport, load_vessels

    config = load_config()
    previous = None
    if args.previous:
        previous = NoonReport.model_validate_json(Path(args.previous).read_text(encoding="utf-8"))
    provider = build_provider(config.llm, load_secrets())
    text = Path(args.file).read_text(encoding="utf-8")
    result = extract_report(text, provider, config, previous, load_vessels())
    if result.report is None:
        print(f"ERROR: no valid extraction ({result.stop_reason})")
        return 2
    print(result.report.model_dump_json(indent=2, exclude_none=True))
    print(f"\nflags: {len(result.flags)}")
    for flag in result.flags:
        reference = f" [{flag.reference}]" if flag.reference else ""
        print(f"  {flag.severity.upper():<8}{flag.rule}: {flag.message}{reference}")
    print(f"cost: ${cost_usd(result.usage, config.llm):.4f}")
    if args.out:
        Path(args.out).write_text(result.report.model_dump_json(indent=2), encoding="utf-8")
    return 0


def _extract_eval(args: argparse.Namespace) -> int:
    from marcopilot.answering.llm import build_provider, cost_usd
    from marcopilot.extraction.evaluate import run_extraction, score_flags, summarize_extraction
    from marcopilot.extraction.generator import load_dataset
    from marcopilot.extraction.schema import load_vessels

    config = load_config()
    rows = load_dataset()
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} reports, estimated cost ~${len(rows) * 0.016:.2f}")
    if not args.yes and not _confirm():
        print("cancelled")
        return 1
    provider = build_provider(config.llm, load_secrets())
    reports, flags, usage = run_extraction(rows, provider, config, load_vessels())
    summary = summarize_extraction(rows, reports)
    print(
        f"\nfield accuracy: {summary.fields_correct}/{summary.fields_total} "
        f"({summary.field_accuracy:.3f}); perfect reports: {summary.perfect_reports}/"
        f"{summary.reports}; failed extractions: {summary.failed}"
    )
    for style, (correct, total) in sorted(summary.by_style.items()):
        print(f"  {style:<6}{correct}/{total} ({correct / total:.3f})")
    if summary.wrong_fields:
        print(f"wrong fields: {dict(summary.wrong_fields.most_common())}")
        print(f"examples: {', '.join(summary.wrong_examples[:15])}")
    print("after extraction:")
    _print_flag_score(score_flags(rows, flags))
    print(f"cost: ${cost_usd(usage, config.llm):.3f}")
    return 0


def _translator(config):
    from marcopilot.answering.llm import build_provider
    from marcopilot.answering.translate import translate_query

    provider = build_provider(config.llm, load_secrets())

    def translate(question: str) -> str | None:
        return translate_query(question, provider, config.llm.translation_effort)[0]

    return translate


def _retrieval_check(args: argparse.Namespace) -> int:
    from marcopilot.retrieval.devcheck import evaluate, load_dev_queries
    from marcopilot.retrieval.retriever import build_retriever

    config = load_config()
    retriever = build_retriever(config)
    translator = _translator(config) if args.translate else None
    if args.scores:
        from marcopilot.retrieval.devcheck import load_out_of_scope, score_profile

        profile = score_profile(retriever, load_dev_queries(), load_out_of_scope(), translator)
        print(f"{'query':<7}{'in scope':<10}{'correct@1':<11}{'top rerank score':>17}")
        for p in sorted(profile, key=lambda p: -p.top_score):
            print(f"{p.query_id:<7}{p.in_scope!s:<10}{p.correct_at_1!s:<11}{p.top_score:>17.2f}")
        return 0
    results = evaluate(retriever, load_dev_queries(), k=args.k, translator=translator)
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
    _add_filter_arguments(search)
    search.set_defaults(handler=_search)

    check = commands.add_parser("retrieval-check", help="compare modes on the dev query set")
    check.add_argument("-k", type=int, default=5)
    check.add_argument("--translate", action="store_true", help="translate Greek queries (API)")
    check.add_argument("--scores", action="store_true", help="top rerank score per query")
    check.set_defaults(handler=_retrieval_check)

    ask = commands.add_parser("ask", help="answer a question with cited sources")
    ask.add_argument("question")
    ask.add_argument("--show-sources", action="store_true", help="list the passages used")
    ask.add_argument("--no-expand", action="store_true", help="only the retrieved chunks")
    _add_filter_arguments(ask)
    ask.set_defaults(handler=_ask)

    config_names = ["baseline", "expand", "no_rerank"]
    eval_retrieval = commands.add_parser(
        "eval-retrieval", help="golden set, retrieval metrics only (no answer calls)"
    )
    eval_retrieval.add_argument("--configs", nargs="+", choices=config_names, default=config_names)
    eval_retrieval.set_defaults(handler=_eval_retrieval)

    evaluation = commands.add_parser("eval", help="golden set, end-to-end answers (paid API)")
    evaluation.add_argument(
        "--configs", nargs="+", choices=config_names, default=["baseline", "expand"]
    )
    evaluation.add_argument("--ids", nargs="+", help="only these question ids, e.g. g01 g46")
    evaluation.add_argument("--limit", type=int, help="only the first N questions")
    evaluation.add_argument("--no-judge", action="store_true", help="skip the faithfulness judge")
    evaluation.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    evaluation.set_defaults(handler=_eval)

    commands.add_parser("noon-generate", help="rebuild the synthetic noon reports").set_defaults(
        handler=_noon_generate
    )
    commands.add_parser("noon-check", help="sanity rules on ground truth, no LLM").set_defaults(
        handler=_noon_check
    )

    extract = commands.add_parser("extract", help="noon report text file to JSON with flags")
    extract.add_argument("file")
    extract.add_argument("--previous", help="JSON of the previous report, for continuity checks")
    extract.add_argument("--out", help="write the extracted JSON here")
    extract.set_defaults(handler=_extract)

    extract_eval = commands.add_parser("extract-eval", help="extraction accuracy (paid API)")
    extract_eval.add_argument("--limit", type=int, help="only the first N reports")
    extract_eval.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    extract_eval.set_defaults(handler=_extract_eval)

    args = parser.parse_args(argv)
    return _run_with_clear_errors(args)


def _run_with_clear_errors(args: argparse.Namespace) -> int:
    """Turn configuration and API failures into one-line messages instead of tracebacks."""
    from marcopilot.answering.llm import LLMError

    try:
        import anthropic
    except ImportError:  # pragma: no cover - the SDK is a project dependency
        anthropic = None
    try:
        return args.handler(args)
    except LLMError as exc:
        print(f"ERROR: {exc}")
    except Exception as exc:
        if anthropic is None or not isinstance(exc, anthropic.AnthropicError):
            raise
        if isinstance(exc, anthropic.AuthenticationError):
            print("ERROR: the API key was rejected; check ANTHROPIC_API_KEY in .env")
        elif isinstance(exc, anthropic.RateLimitError):
            print("ERROR: rate limited by the API; wait a minute and retry")
        elif isinstance(exc, anthropic.APIStatusError):
            print(f"ERROR: API error {exc.status_code}: {exc.message}")
        elif isinstance(exc, anthropic.APIConnectionError):
            print("ERROR: could not reach the Claude API (network)")
        else:
            raise
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
