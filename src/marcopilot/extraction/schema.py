"""Noon report schema and vessel profiles.

NoonReport records what the report SAYS, not what it should say: a value that fails a sanity
check is still extracted and then flagged. Types are enforced by Pydantic; plausibility is the
job of checks.py, so a bad report is reported to a human rather than rejected by a parser.

Every field is required but nullable, because structured outputs need an explicit answer for
each field: null means "not stated in the report".
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from marcopilot.config import PROJECT_ROOT

NOON_DIR = PROJECT_ROOT / "data" / "synthetic" / "noon_reports"
FUELS = ("hfo", "vlsfo", "mgo")


class NoonReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vessel_name: str | None
    imo_number: str | None
    voyage_number: str | None
    report_datetime_utc: str | None = Field(description="ISO 8601 UTC, e.g. 2026-10-16T10:00:00Z")
    latitude: float | None = Field(description="Decimal degrees, south negative")
    longitude: float | None = Field(description="Decimal degrees, west negative")
    distance_nm: float | None
    steaming_hours: float | None
    avg_speed_kn: float | None
    me_rpm: float | None
    wind_bf: int | None
    sea_state: int | None
    cargo_mt: float | None
    consumption_hfo_t: float | None
    consumption_vlsfo_t: float | None
    consumption_mgo_t: float | None
    rob_hfo_t: float | None
    rob_vlsfo_t: float | None
    rob_mgo_t: float | None
    bunkered_hfo_t: float | None
    bunkered_vlsfo_t: float | None
    bunkered_mgo_t: float | None
    remarks: str | None

    def fuel(self, prefix: str, fuel: str) -> float | None:
        return getattr(self, f"{prefix}_{fuel}_t")

    @property
    def total_consumption_t(self) -> float | None:
        values = [self.fuel("consumption", f) for f in FUELS]
        known = [v for v in values if v is not None]
        return sum(known) if known else None


class FuelQuantity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fuel: Literal["hfo", "vlsfo", "mgo"]
    tonnes: float


class LLMNoonReport(BaseModel):
    """What the model returns. Structured outputs allow at most 16 nullable parameters, so fuel
    figures are lists holding only the fuels the report states, instead of nine nullable fields.
    """

    model_config = ConfigDict(extra="forbid")

    vessel_name: str | None
    imo_number: str | None
    voyage_number: str | None
    report_datetime_utc: str | None = Field(description="ISO 8601 UTC, e.g. 2026-10-16T10:00:00Z")
    latitude: float | None = Field(description="Decimal degrees, south negative")
    longitude: float | None = Field(description="Decimal degrees, west negative")
    distance_nm: float | None
    steaming_hours: float | None
    avg_speed_kn: float | None
    me_rpm: float | None
    wind_bf: int | None
    sea_state: int | None
    cargo_mt: float | None
    consumption: list[FuelQuantity]
    rob: list[FuelQuantity]
    bunkered: list[FuelQuantity]
    remarks: str | None

    def to_report(self) -> NoonReport:
        data = self.model_dump(exclude={"consumption", "rob", "bunkered"})
        for prefix, quantities in (
            ("consumption", self.consumption),
            ("rob", self.rob),
            ("bunkered", self.bunkered),
        ):
            stated = {q.fuel: q.tonnes for q in quantities}
            data.update({f"{prefix}_{fuel}_t": stated.get(fuel) for fuel in FUELS})
        return NoonReport(**data)

    @classmethod
    def from_report(cls, report: NoonReport) -> LLMNoonReport:
        data = report.model_dump()
        lists: dict[str, list[FuelQuantity]] = {}
        for prefix in ("consumption", "rob", "bunkered"):
            values = {fuel: data.pop(f"{prefix}_{fuel}_t") for fuel in FUELS}
            lists[prefix] = [
                FuelQuantity(fuel=fuel, tonnes=tonnes)
                for fuel, tonnes in values.items()
                if tonnes is not None
            ]
        return cls(**data, **lists)


class VesselProfile(BaseModel):
    """Expected consumption: total t/day = k * speed^3 + aux_t_per_day (fitted per ship)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    imo: str
    ship_type: str
    k_laden: float
    k_ballast: float
    aux_t_per_day: float

    def expected_consumption_t(self, speed_kn: float, hours: float, laden: bool) -> float:
        k = self.k_laden if laden else self.k_ballast
        return (k * speed_kn**3 + self.aux_t_per_day) * hours / 24.0


def load_vessels(path: Path = NOON_DIR / "vessels.yaml") -> dict[str, VesselProfile]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    vessels = [VesselProfile.model_validate(v) for v in raw["vessels"]]
    return {v.imo: v for v in vessels}


def find_vessel(report: NoonReport, vessels: dict[str, VesselProfile]) -> VesselProfile | None:
    if report.imo_number in vessels:
        return vessels[report.imo_number]
    name = (report.vessel_name or "").lower()
    return next((v for v in vessels.values() if name and v.name.lower() in name), None)


def imo_check_digit_ok(imo: str) -> bool:
    """IMO numbers: 7 digits; the last equals the units digit of the weighted sum of the first 6."""
    if len(imo) != 7 or not imo.isdigit():
        return False
    total = sum(int(digit) * weight for digit, weight in zip(imo[:6], range(7, 1, -1), strict=True))
    return total % 10 == int(imo[6])
