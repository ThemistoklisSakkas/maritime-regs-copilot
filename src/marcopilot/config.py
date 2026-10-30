"""Application configuration.

Two separate sources, on purpose:
- AppConfig: non-secret settings from config/settings.yaml (committed, reviewable in git).
- Secrets:   API keys from environment variables or .env (never committed).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
CONFIG_PATH_ENV_VAR = "MARCOPILOT_CONFIG"


class _StrictModel(BaseModel):
    """Rejects unknown keys and is immutable once loaded."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_StrictModel):
    raw_dir: Path = Path("data/raw")
    private_dir: Path = Path("data/private")
    synthetic_dir: Path = Path("data/synthetic")
    processed_dir: Path = Path("data/processed")

    def resolved(self, root: Path) -> PathsConfig:
        """Return a copy with every relative path anchored at `root`."""
        updates = {
            name: value if value.is_absolute() else root / value
            for name, value in self.model_dump().items()
        }
        return self.model_copy(update=updates)


class ChunkingConfig(_StrictModel):
    max_tokens: int = Field(default=400, gt=0)
    overlap_tokens: int = Field(default=50, ge=0)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("chunking.overlap_tokens must be smaller than chunking.max_tokens")
        return self


Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LLMConfig(_StrictModel):
    provider: Literal["anthropic", "ollama"] = "anthropic"
    anthropic_model: str = "claude-opus-5-5"
    answer_effort: Effort = "medium"
    translation_effort: Effort = "low"
    max_tokens: int = Field(default=8000, gt=0)
    request_timeout_s: float = Field(default=180.0, gt=0)  # fail fast instead of hanging
    use_fallbacks: bool = True  # re-run a safety-classifier refusal on Anthropic's fallback model
    price_input_per_mtok: float = Field(default=4.0, ge=0)  # USD, for cost reporting only
    price_output_per_mtok: float = Field(default=20.0, ge=0)
    ollama_model: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"


class AnsweringConfig(_StrictModel):
    translate_queries: bool = True  # translate non-English questions for the BM25 + rerank legs
    # Below this cross-encoder score the best passage is treated as irrelevant and the system
    # answers "not found" without calling the LLM. Calibrated on the dev set (see RESULTS.md).
    min_rerank_score: float = -1.0
    max_sources: int = Field(default=5, gt=0)
    # Unit expansion: also pass the other chunks of each retrieved Article/section, so a hit on
    # Article 2(6) brings Article 2(1) with it, within a total context budget.
    expand_units: bool = True
    max_context_tokens: int = Field(default=3000, gt=0)


RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class RetrievalConfig(_StrictModel):
    mode: RetrievalMode = "hybrid_rerank"
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_query_prefix: str = "query: "  # E5 models are trained with these prefixes
    embedding_passage_prefix: str = "passage: "
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    candidates_per_retriever: int = Field(default=50, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    rerank_top_n: int = Field(default=20, gt=0)
    top_k: int = Field(default=5, gt=0)

    @model_validator(mode="after")
    def _consistent_sizes(self) -> RetrievalConfig:
        if self.top_k > self.rerank_top_n:
            raise ValueError("retrieval.top_k must not exceed retrieval.rerank_top_n")
        if self.rerank_top_n > self.candidates_per_retriever:
            raise ValueError("retrieval.rerank_top_n must not exceed candidates_per_retriever")
        return self


class ExtractionConfig(_StrictModel):
    effort: Effort = "low"
    # Limits from SMS-OP-08 section 4 (company procedure), so they stay reviewable here.
    speed_tolerance_kn: float = Field(default=0.3, gt=0)
    rob_tolerance_t: float = Field(default=0.5, gt=0)
    consumption_min_ratio: float = Field(default=0.6, gt=0)
    consumption_max_ratio: float = Field(default=1.2, gt=0)
    position_tolerance_ratio: float = Field(default=0.10, gt=0)  # of the reported distance
    position_tolerance_min_nm: float = Field(default=15.0, gt=0)
    time_tolerance_h: float = Field(default=1.5, gt=0)
    max_speed_kn: float = Field(default=25.0, gt=0)
    max_steaming_hours: float = Field(default=26.0, gt=0)


class AppConfig(_StrictModel):
    paths: PathsConfig = PathsConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    answering: AnsweringConfig = AnsweringConfig()
    extraction: ExtractionConfig = ExtractionConfig()
    llm: LLMConfig = LLMConfig()


class Secrets(BaseSettings):
    """Secrets are wrapped in SecretStr so they never appear in logs or reprs."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    anthropic_api_key: SecretStr | None = None


def load_config(path: Path | None = None, root: Path = PROJECT_ROOT) -> AppConfig:
    """Load and validate settings.yaml.

    Lookup order: explicit `path` argument, then $MARCOPILOT_CONFIG, then config/settings.yaml.
    """
    if path is None:
        path = Path(os.environ.get(CONFIG_PATH_ENV_VAR, DEFAULT_CONFIG_PATH))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    config = AppConfig.model_validate(raw)
    return config.model_copy(update={"paths": config.paths.resolved(root)})


def load_secrets() -> Secrets:
    return Secrets()
