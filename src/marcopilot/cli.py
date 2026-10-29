"""Command-line entry point: `marcopilot <command>`.

Phase 0 only has `show-config`; later phases add ingest, ask, eval and extract.
"""

from __future__ import annotations

import argparse
import json

from marcopilot.config import load_config, load_secrets


def _show_config(_: argparse.Namespace) -> int:
    config = load_config()
    secrets = load_secrets()
    print(json.dumps(config.model_dump(mode="json"), indent=2))
    key_state = "set" if secrets.anthropic_api_key else "NOT set"
    print(f"ANTHROPIC_API_KEY: {key_state}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marcopilot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("show-config", help="print effective settings").set_defaults(
        handler=_show_config
    )
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
