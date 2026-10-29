"""Guards the copyright rule: no third-party document or derived text is ever tracked by git."""

import shutil
import subprocess

import pytest

from marcopilot.config import PROJECT_ROOT

FORBIDDEN_PREFIXES = ("data/raw/", "data/private/", "data/processed/")


def _git(*args: str) -> list[str]:
    result = subprocess.run(
        ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    )
    return [line for line in result.stdout.splitlines() if line]


@pytest.fixture(scope="module")
def tracked_and_staged() -> list[str]:
    if shutil.which("git") is None or not (PROJECT_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    return sorted(set(_git("ls-files") + _git("diff", "--cached", "--name-only")))


def test_no_source_documents_or_derived_data_are_tracked(tracked_and_staged):
    offending = [
        f
        for f in tracked_and_staged
        if f.startswith(FORBIDDEN_PREFIXES) and not f.endswith(".gitkeep")
    ]
    assert offending == []


def test_no_pdf_outside_test_fixtures(tracked_and_staged):
    pdfs = [f for f in tracked_and_staged if f.lower().endswith(".pdf")]
    assert all(f.startswith("tests/fixtures/") for f in pdfs), pdfs


def test_fetched_files_are_ignored_by_git():
    if shutil.which("git") is None or not (PROJECT_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    ignored = subprocess.run(
        [
            "git",
            "check-ignore",
            "data/raw/eu_fueleu.xhtml",
            "data/private/solas.pdf",
            "data/processed/chunks.jsonl",
            ".env",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert len(ignored) == 4
