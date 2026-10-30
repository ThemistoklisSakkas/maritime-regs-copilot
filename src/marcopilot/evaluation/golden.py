"""Golden set schema and loader (data/eval/golden_set.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from marcopilot.config import PROJECT_ROOT

GOLDEN_SET = PROJECT_ROOT / "data" / "eval" / "golden_set.yaml"

Role = Literal["bridge", "engine", "hsqe", "superintendent", "chartering"]
Flag = Literal["amendment", "not_loaded", "company"]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unit: str  # "<doc_id>::<unit_id>"
    paras: list[str] | None = None  # paragraph labels holding the answer; None = whole unit


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    role: Role
    lang: Literal["en", "el"]
    question: str
    answerable: bool
    expected: list[Evidence] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)  # alternatives separated by "|"
    flags: list[Flag] = Field(default_factory=list)

    @model_validator(mode="after")
    def _expected_iff_answerable(self) -> GoldenQuestion:
        if self.answerable and not self.expected:
            raise ValueError(f"{self.id}: answerable question needs expected evidence")
        if not self.answerable and (self.expected or self.key_facts or self.flags):
            raise ValueError(f"{self.id}: unanswerable question must not list evidence")
        return self


def load_golden_set(path: Path = GOLDEN_SET) -> list[GoldenQuestion]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = [GoldenQuestion.model_validate(q) for q in raw["questions"]]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in golden set")
    return questions
