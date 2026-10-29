import json

import httpx
import pytest

from marcopilot.ingestion.fetch import FetchError, fetch_sources, validate_payload

PDF_BYTES = b"%PDF-1.7 fake"


def _client(responses):
    calls = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        return next(calls)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_validate_payload_rejects_bot_challenge_and_wrong_type():
    with pytest.raises(FetchError, match="empty"):
        validate_payload("eurlex_xhtml", b"")
    with pytest.raises(FetchError, match="not a PDF"):
        validate_payload("pdf", b"<html>login</html>")
    validate_payload("pdf", PDF_BYTES)


def test_retries_transient_errors_then_downloads_and_logs(tmp_path, make_spec):
    spec = make_spec("pdf")
    client = _client([httpx.Response(503), httpx.Response(200, content=PDF_BYTES)])
    [result] = fetch_sources([spec], tmp_path, client=client, sleep=lambda s: None)
    assert result.status == "downloaded"
    assert (tmp_path / "test_src.pdf").read_bytes() == PDF_BYTES
    log = json.loads((tmp_path / "fetch_log.json").read_text())
    assert log["test_src"]["sha256"] == result.sha256


def test_existing_file_is_not_downloaded_again(tmp_path, make_spec):
    (tmp_path / "test_src.pdf").write_bytes(PDF_BYTES)
    [result] = fetch_sources([make_spec("pdf")], tmp_path, client=_client([]))
    assert result.status == "cached"


def test_permanent_error_fails_without_writing(tmp_path, make_spec):
    client = _client([httpx.Response(404)])
    [result] = fetch_sources([make_spec("pdf")], tmp_path, client=client, sleep=lambda s: None)
    assert (result.status, result.error) == ("failed", "HTTP 404")
    assert not (tmp_path / "test_src.pdf").exists()
