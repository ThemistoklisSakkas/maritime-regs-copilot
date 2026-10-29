"""Metadata filters, applied before ranking so excluded chunks can never be returned."""

from __future__ import annotations

from datetime import date

import numpy as np
from pydantic import BaseModel, ConfigDict

from marcopilot.models import Chunk

# A specific ship type is also covered by rules written for its broader category.
SHIP_TYPE_PARENTS: dict[str, set[str]] = {
    "bulk_carrier": {"cargo"},
    "general_cargo": {"cargo"},
    "container": {"cargo"},
    "product_tanker": {"tanker", "cargo"},
    "tanker": {"cargo"},
    "gas_carrier": {"cargo"},
    "cruise": {"passenger"},
    "ro_pax": {"passenger", "cargo"},
}


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_ids: list[str] | None = None
    jurisdictions: list[str] | None = None
    doc_types: list[str] | None = None
    origins: list[str] | None = None
    ship_type: str | None = None
    # Exclude texts that only apply after this date. We store when each loaded text applies
    # from, not when it was superseded, so this cannot recover an older version.
    as_of: date | None = None

    def is_empty(self) -> bool:
        return all(value is None for value in self.model_dump().values())


def ship_type_matches(requested: str, chunk_types: list[str]) -> bool:
    if "all" in chunk_types:
        return True
    wanted = {requested} | SHIP_TYPE_PARENTS.get(requested, set())
    return bool(wanted & set(chunk_types))


def matches(chunk: Chunk, filters: SearchFilters) -> bool:
    meta = chunk.meta
    if filters.doc_ids is not None and meta.doc_id not in filters.doc_ids:
        return False
    if filters.jurisdictions is not None and meta.jurisdiction not in filters.jurisdictions:
        return False
    if filters.doc_types is not None and meta.doc_type not in filters.doc_types:
        return False
    if filters.origins is not None and meta.origin not in filters.origins:
        return False
    if filters.ship_type is not None and not ship_type_matches(filters.ship_type, meta.ship_types):
        return False
    return not (
        filters.as_of is not None
        and meta.effective_date is not None
        and meta.effective_date > filters.as_of
    )


def build_mask(chunks: list[Chunk], filters: SearchFilters | None) -> np.ndarray:
    if filters is None or filters.is_empty():
        return np.ones(len(chunks), dtype=bool)
    return np.array([matches(c, filters) for c in chunks], dtype=bool)
