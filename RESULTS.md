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
