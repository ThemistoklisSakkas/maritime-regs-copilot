from pathlib import Path

import pytest
from pydantic import ValidationError

from marcopilot.config import DEFAULT_CONFIG_PATH, Secrets, load_config


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "settings.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_committed_settings_file_is_valid():
    config = load_config(DEFAULT_CONFIG_PATH)
    assert config.llm.provider in {"anthropic", "ollama"}
    assert config.chunking.overlap_tokens < config.chunking.max_tokens


def test_empty_file_falls_back_to_defaults(tmp_path):
    config = load_config(write_yaml(tmp_path, ""), root=tmp_path)
    assert config.chunking.max_tokens == 400
    assert config.llm.provider == "anthropic"


def test_relative_paths_are_resolved_against_root(tmp_path):
    config = load_config(write_yaml(tmp_path, "paths:\n  raw_dir: data/raw\n"), root=tmp_path)
    assert config.paths.raw_dir == tmp_path / "data" / "raw"
    assert config.paths.raw_dir.is_absolute()


def test_unknown_key_is_rejected(tmp_path):
    # A typo such as "max_token" must fail loudly, not be silently ignored.
    with pytest.raises(ValidationError):
        load_config(write_yaml(tmp_path, "chunking:\n  max_token: 300\n"), root=tmp_path)


def test_overlap_must_be_smaller_than_chunk(tmp_path):
    text = "chunking:\n  max_tokens: 100\n  overlap_tokens: 100\n"
    with pytest.raises(ValidationError, match="overlap_tokens"):
        load_config(write_yaml(tmp_path, text), root=tmp_path)


def test_retrieval_sizes_must_be_consistent(tmp_path):
    text = "retrieval:\n  top_k: 30\n  rerank_top_n: 20\n"
    with pytest.raises(ValidationError, match="top_k"):
        load_config(write_yaml(tmp_path, text), root=tmp_path)


def test_unsupported_provider_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write_yaml(tmp_path, "llm:\n  provider: openai\n"), root=tmp_path)


def test_config_path_can_come_from_environment(tmp_path, monkeypatch):
    path = write_yaml(tmp_path, "llm:\n  provider: ollama\n")
    monkeypatch.setenv("MARCOPILOT_CONFIG", str(path))
    assert load_config(root=tmp_path).llm.provider == "ollama"


def test_api_key_is_read_from_env_and_masked(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-123")
    secrets = Secrets(_env_file=None)
    assert secrets.anthropic_api_key.get_secret_value() == "sk-test-123"
    assert "sk-test-123" not in repr(secrets)
