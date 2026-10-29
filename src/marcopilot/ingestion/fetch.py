"""Download public sources listed in the manifest into data/raw/ (gitignored).

Each download is validated (non-empty, right file type), written atomically and recorded
with its SHA-256 in fetch_log.json, so you can prove which exact bytes were indexed.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from marcopilot.models import FILE_EXTENSIONS, SourceSpec

USER_AGENT = "Mozilla/5.0 (compatible; marcopilot/0.1; maritime regulations research)"
FETCH_LOG_NAME = "fetch_log.json"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

REQUEST_HEADERS: dict[str, dict[str, str]] = {
    # Cellar content negotiation: ask for the English XHTML manifestation.
    "eurlex_xhtml": {"Accept": "application/xhtml+xml", "Accept-Language": "eng"},
    "ecfr_xml": {"Accept": "application/xml"},
    "pdf": {},
}


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class FetchResult:
    source_id: str
    status: str  # "downloaded" | "cached" | "failed"
    path: Path
    sha256: str = ""
    size: int = 0
    error: str = ""


def validate_payload(fmt: str, content: bytes) -> None:
    """Reject empty bodies and bot-challenge pages before they reach a parser."""
    if not content.strip():
        raise FetchError("empty response body (possibly a bot challenge page)")
    head = content.lstrip()[:200].lower()
    if fmt == "pdf" and not content.startswith(b"%PDF"):
        raise FetchError("response is not a PDF")
    if fmt in {"eurlex_xhtml", "ecfr_xml"} and not head.startswith(b"<"):
        raise FetchError("response is not XML/XHTML")
    if fmt == "eurlex_xhtml" and b"<html" not in content[:2000].lower():
        raise FetchError("response is not an XHTML document")


def download(
    client: httpx.Client,
    spec: SourceSpec,
    retries: int = 4,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """GET with exponential backoff on transient errors (eCFR returns 503 intermittently)."""
    assert spec.url is not None
    last_error = ""
    for attempt in range(retries + 1):
        try:
            response = client.get(spec.url, headers=REQUEST_HEADERS[spec.format])
        except httpx.TransportError as exc:
            last_error = f"transport error: {exc}"
        else:
            if response.status_code == 200:
                validate_payload(spec.format, response.content)
                return response.content
            last_error = f"HTTP {response.status_code}"
            if response.status_code not in RETRYABLE_STATUS:
                break
        if attempt < retries:
            sleep(backoff_s * 2**attempt)
    raise FetchError(last_error)


def _write_atomic(path: Path, content: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(path)


def fetch_sources(
    specs: list[SourceSpec],
    raw_dir: Path,
    force: bool = False,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[FetchResult]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    log_path = raw_dir / FETCH_LOG_NAME
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    own_client = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60.0
    )
    results = []
    try:
        for spec in specs:
            if spec.origin != "public":
                continue
            path = raw_dir / f"{spec.id}{FILE_EXTENSIONS[spec.format]}"
            if path.exists() and not force:
                results.append(FetchResult(spec.id, "cached", path, size=path.stat().st_size))
                continue
            try:
                content = download(client, spec, sleep=sleep)
            except FetchError as exc:
                results.append(FetchResult(spec.id, "failed", path, error=str(exc)))
                continue
            _write_atomic(path, content)
            digest = hashlib.sha256(content).hexdigest()
            log[spec.id] = {
                "url": spec.url,
                "sha256": digest,
                "bytes": len(content),
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            results.append(FetchResult(spec.id, "downloaded", path, digest, len(content)))
    finally:
        if own_client:
            client.close()
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    return results
