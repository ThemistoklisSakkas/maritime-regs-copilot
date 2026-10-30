"""LLM providers behind one small interface: Claude API (default) or a local Ollama model.

The rest of the system only sees `structured()` (JSON matching a Pydantic schema) and
`text()`, so switching provider is a config change, not a code change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from marcopilot.config import Effort, LLMConfig, Secrets

T = TypeVar("T", bound=BaseModel)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0  # includes the model's (hidden) thinking tokens

    def __add__(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens
        )


@dataclass(frozen=True)
class LLMResult[T]:
    data: T | None  # None when the model refused or the output did not match the schema
    stop_reason: str
    usage: LLMUsage
    model: str


class LLMProvider(Protocol):
    name: str

    def structured(
        self, system: str, user: str, schema: type[T], effort: Effort
    ) -> LLMResult[T]: ...

    def text(self, system: str, user: str, effort: Effort) -> tuple[str, LLMUsage]: ...


def json_schema(schema: type[BaseModel]) -> dict:
    """JSON schema for structured outputs; every model uses extra="forbid", so it is closed."""
    return schema.model_json_schema()


# --------------------------------------------------------------------------- Claude API


class AnthropicProvider:
    def __init__(self, config: LLMConfig, api_key: str, client=None) -> None:
        import anthropic

        self.name = config.anthropic_model
        self._config = config
        self._client = client or anthropic.Anthropic(
            api_key=api_key, max_retries=3, timeout=config.request_timeout_s
        )

    def _create(self, system: str, user: str, effort: Effort, schema: dict | None):
        output_config: dict = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs = {
            "model": self._config.anthropic_model,
            "max_tokens": self._config.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": output_config,
        }
        if self._config.use_fallbacks:
            return self._client.beta.messages.create(
                betas=[FALLBACK_BETA], fallbacks="default", **kwargs
            )
        return self._client.messages.create(**kwargs)

    @staticmethod
    def _text_of(response) -> str:
        return "".join(block.text for block in response.content if block.type == "text")

    @staticmethod
    def _usage(response) -> LLMUsage:
        return LLMUsage(response.usage.input_tokens, response.usage.output_tokens)

    def structured(self, system: str, user: str, schema: type[T], effort: Effort) -> LLMResult[T]:
        response = self._create(system, user, effort, json_schema(schema))
        usage = self._usage(response)
        if response.stop_reason != "end_turn":  # refusal, max_tokens ...
            return LLMResult(None, response.stop_reason, usage, response.model)
        try:
            data = schema.model_validate_json(self._text_of(response))
        except ValidationError:
            return LLMResult(None, "invalid_output", usage, response.model)
        return LLMResult(data, response.stop_reason, usage, response.model)

    def text(self, system: str, user: str, effort: Effort) -> tuple[str, LLMUsage]:
        response = self._create(system, user, effort, None)
        return self._text_of(response).strip(), self._usage(response)


# --------------------------------------------------------------------------- Ollama (local)


class OllamaProvider:
    """Local model through Ollama's HTTP API; `effort` has no equivalent and is ignored."""

    def __init__(self, config: LLMConfig, client: httpx.Client | None = None) -> None:
        self.name = f"ollama:{config.ollama_model}"
        self._config = config
        self._client = client or httpx.Client(base_url=config.ollama_base_url, timeout=600.0)

    def _chat(self, system: str, user: str, schema: dict | None) -> dict:
        body = {
            "model": self._config.ollama_model,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if schema is not None:
            body["format"] = schema
        try:
            response = self._client.post("/api/chat", json=body)
        except httpx.ConnectError as exc:
            raise LLMError(f"Ollama is not reachable at {self._config.ollama_base_url}") from exc
        if response.status_code != 200:
            raise LLMError(f"Ollama error {response.status_code}: {response.text[:200]}")
        return response.json()

    @staticmethod
    def _usage(payload: dict) -> LLMUsage:
        return LLMUsage(payload.get("prompt_eval_count", 0), payload.get("eval_count", 0))

    def structured(self, system: str, user: str, schema: type[T], effort: Effort) -> LLMResult[T]:
        payload = self._chat(system, user, json_schema(schema))
        usage = self._usage(payload)
        try:
            data = schema.model_validate(json.loads(payload["message"]["content"]))
        except (ValidationError, json.JSONDecodeError, KeyError):
            return LLMResult(None, "invalid_output", usage, self.name)
        return LLMResult(data, "end_turn", usage, self.name)

    def text(self, system: str, user: str, effort: Effort) -> tuple[str, LLMUsage]:
        payload = self._chat(system, user, None)
        return payload["message"]["content"].strip(), self._usage(payload)


def build_provider(config: LLMConfig, secrets: Secrets) -> LLMProvider:
    if config.provider == "ollama":
        return OllamaProvider(config)
    key = secrets.anthropic_api_key.get_secret_value() if secrets.anthropic_api_key else ""
    if not key:
        raise LLMError("ANTHROPIC_API_KEY is not set: add it to .env (see .env.example)")
    if key.startswith("apikey_"):
        raise LLMError(
            "ANTHROPIC_API_KEY holds a key ID (apikey_...), not the secret key. The secret starts "
            "with sk-ant- and is shown only once, when the key is created: create a new key."
        )
    if not key.startswith("sk-ant-"):
        raise LLMError("ANTHROPIC_API_KEY does not look like an Anthropic API key (sk-ant-...)")
    return AnthropicProvider(config, key)


def cost_usd(usage: LLMUsage, config: LLMConfig) -> float:
    return (
        usage.input_tokens * config.price_input_per_mtok
        + usage.output_tokens * config.price_output_per_mtok
    ) / 1_000_000
