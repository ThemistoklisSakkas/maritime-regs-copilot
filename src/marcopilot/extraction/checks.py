"""Deterministic sanity checks on a noon report.

These are plain arithmetic and physics, not an LLM opinion: the same report always gets the
same flags, and each flag names the rule and the procedure paragraph behind it. A flag is a
question for a human ("why does this not add up?"), not an automatic correction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from marcopilot.config import ExtractionConfig
from marcopilot.extraction.schema import FUELS, NoonReport, VesselProfile, imo_check_digit_ok

Severity = Literal["error", "warning", "info"]
EARTH_RADIUS_NM = 3440.065
REQUIRED_FIELDS = (
    "vessel_name",
    "report_datetime_utc",
    "latitude",
    "longitude",
    "distance_nm",
    "steaming_hours",
    "avg_speed_kn",
    "me_rpm",
    "wind_bf",
    "sea_state",
    "cargo_mt",
)  # fmt: skip  (SMS-OP-08 paragraph 3.1)


@dataclass(frozen=True)
class Flag:
    rule: str
    severity: Severity
    message: str
    reference: str = ""


def great_circle_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlam = phi2 - phi1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_NM * math.asin(math.sqrt(a))


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def check_report(
    report: NoonReport,
    previous: NoonReport | None,
    vessel: VesselProfile | None,
    limits: ExtractionConfig,
) -> list[Flag]:
    flags = _check_required(report) + _check_ranges(report, limits) + _check_speed(report, limits)
    flags += _check_consumption(report, vessel, limits)
    if previous is not None:
        flags += _check_rob(report, previous, limits)
        flags += _check_position(report, previous, limits)
        flags += _check_time(report, previous, limits)
    return flags


def _check_required(r: NoonReport) -> list[Flag]:
    missing = [name for name in REQUIRED_FIELDS if getattr(r, name) is None]
    fuels_stated = any(r.fuel("consumption", f) is not None for f in FUELS)
    missing += [] if fuels_stated else ["fuel consumption"]
    if not missing:
        return []
    message = f"Required fields not stated: {', '.join(missing)}"
    return [Flag("MISSING_FIELD", "warning", message, "SMS-OP-08 3.1")]


def _check_ranges(r: NoonReport, limits: ExtractionConfig) -> list[Flag]:
    flags: list[Flag] = []

    def bad(message: str) -> None:
        flags.append(Flag("RANGE", "error", message))

    if r.latitude is not None and abs(r.latitude) > 90:
        bad(f"Latitude {r.latitude} is outside +/-90")
    if r.longitude is not None and abs(r.longitude) > 180:
        bad(f"Longitude {r.longitude} is outside +/-180")
    if r.avg_speed_kn is not None and not 0 <= r.avg_speed_kn <= limits.max_speed_kn:
        bad(f"Average speed {r.avg_speed_kn} kn is implausible")
    if r.steaming_hours is not None and not 0 < r.steaming_hours <= limits.max_steaming_hours:
        bad(f"Steaming time {r.steaming_hours} h is implausible for a noon report")
    if r.wind_bf is not None and not 0 <= r.wind_bf <= 12:
        bad(f"Wind force {r.wind_bf} is outside the Beaufort scale")
    if r.sea_state is not None and not 0 <= r.sea_state <= 9:
        bad(f"Sea state {r.sea_state} is outside the Douglas scale")
    negatives = [name for name in ("distance_nm", "cargo_mt") if (getattr(r, name) or 0) < 0] + [
        f"{prefix} {fuel}"
        for prefix in ("consumption", "rob", "bunkered")
        for fuel in FUELS
        if (r.fuel(prefix, fuel) or 0) < 0
    ]
    if negatives:
        bad(f"Negative values: {', '.join(negatives)}")
    if r.imo_number and not imo_check_digit_ok(r.imo_number):
        flags.append(
            Flag("IMO_CHECK_DIGIT", "error", f"IMO number {r.imo_number} fails its check digit")
        )
    return flags


def _check_speed(r: NoonReport, limits: ExtractionConfig) -> list[Flag]:
    if not (r.distance_nm is not None and r.steaming_hours and r.avg_speed_kn is not None):
        return []
    computed = r.distance_nm / r.steaming_hours
    if abs(computed - r.avg_speed_kn) <= limits.speed_tolerance_kn:
        return []
    return [
        Flag(
            "SPEED_DISTANCE",
            "error",
            f"Reported speed {r.avg_speed_kn} kn, but {r.distance_nm} nm in {r.steaming_hours} h "
            f"gives {computed:.2f} kn",
            "SMS-OP-08 4.1",
        )
    ]


def _check_consumption(
    r: NoonReport, vessel: VesselProfile | None, limits: ExtractionConfig
) -> list[Flag]:
    total = r.total_consumption_t
    if vessel is None or total is None or not r.steaming_hours or r.avg_speed_kn is None:
        return []
    expected = vessel.expected_consumption_t(
        r.avg_speed_kn, r.steaming_hours, laden=(r.cargo_mt or 0) > 0
    )
    ratio = total / expected
    if limits.consumption_min_ratio <= ratio <= limits.consumption_max_ratio:
        return []
    message = f"Consumption {total:.1f} t is {ratio:.0%} of the expected {expected:.1f} t"
    if r.remarks:
        return [
            Flag(
                "CONSUMPTION_EXPLAINED", "info", f"{message}; remarks: {r.remarks}", "SMS-OP-08 4.3"
            )
        ]
    return [
        Flag(
            "CONSUMPTION_RANGE",
            "warning",
            f"{message}, with no explanation in remarks",
            "SMS-OP-08 4.3",
        )
    ]


def _check_rob(r: NoonReport, previous: NoonReport, limits: ExtractionConfig) -> list[Flag]:
    flags = []
    for fuel in FUELS:
        before, after = previous.fuel("rob", fuel), r.fuel("rob", fuel)
        if before is None or after is None:
            continue
        used = r.fuel("consumption", fuel) or 0.0
        received = r.fuel("bunkered", fuel) or 0.0
        expected = before - used + received
        if abs(expected - after) > limits.rob_tolerance_t:
            flags.append(
                Flag(
                    "ROB_CONTINUITY",
                    "error",
                    f"{fuel.upper()} ROB {after} t, expected {expected:.1f} t (previous {before} - "
                    f"consumed {used} + bunkered {received})",
                    "SMS-OP-08 4.2",
                )
            )
    return flags


def _check_position(r: NoonReport, previous: NoonReport, limits: ExtractionConfig) -> list[Flag]:
    points = (previous.latitude, previous.longitude, r.latitude, r.longitude)
    if any(p is None for p in points) or r.distance_nm is None:
        return []
    moved = great_circle_nm(*points)
    tolerance = max(
        limits.position_tolerance_min_nm, limits.position_tolerance_ratio * r.distance_nm
    )
    if abs(moved - r.distance_nm) <= tolerance:
        return []
    return [
        Flag(
            "POSITION_JUMP",
            "warning",
            f"Positions are {moved:.0f} nm apart, but the reported distance is {r.distance_nm} nm",
        )
    ]


def _check_time(r: NoonReport, previous: NoonReport, limits: ExtractionConfig) -> list[Flag]:
    now, before = parse_utc(r.report_datetime_utc), parse_utc(previous.report_datetime_utc)
    if now is None or before is None or r.steaming_hours is None:
        return []
    elapsed = (now - before).total_seconds() / 3600
    if abs(elapsed - r.steaming_hours) <= limits.time_tolerance_h:
        return []
    return [
        Flag(
            "TIME_GAP",
            "warning",
            f"{elapsed:.1f} h since the previous report, but steaming time is {r.steaming_hours} h",
        )
    ]
