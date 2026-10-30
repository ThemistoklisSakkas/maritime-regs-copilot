"""Synthetic noon report generator (seeded, so the dataset is reproducible).

Each series simulates consecutive noon reports of one ship, then renders them in one of three
styles a shore office really receives: a labelled form, a telex-style block, and a free-text
email (with European number formats). Faults are injected by an explicit plan, not at random,
so every rule is exercised. Faults that change running state (ROB, position, time) are placed in
the last report of a series, so they cannot cascade into the next report's checks.

`faults` lists the rule ids the checks must raise. Two traps must raise nothing: a bunkering
that legitimately raises ROB, and high consumption explained in the remarks.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from marcopilot.extraction.schema import NOON_DIR, NoonReport, VesselProfile, load_vessels

DATASET = NOON_DIR / "dataset.jsonl"
SEED = 20261030
REPORTS_PER_SERIES = 5


@dataclass(frozen=True)
class Series:
    imo: str
    style: str  # form | telex | prose
    voyage: str
    lat: float
    lon: float
    course_deg: float
    speed_kn: float
    cargo_mt: float
    main_fuel: str
    rob_main: float
    rob_mgo: float
    tz_hours: int
    start: datetime
    faults: dict[int, str] = field(default_factory=dict)  # report index -> fault name
    bunkers_at: int | None = None


def _day(month: int, day: int) -> datetime:
    return datetime(2026, month, day, tzinfo=UTC)


SERIES = [
    Series(
        "9000015",
        "form",
        "2604",
        35.6,
        18.2,
        95,
        12.6,
        52000,
        "vlsfo",
        820,
        96,
        2,
        _day(9, 3),
        {1: "speed_mismatch", 4: "rob_jump"},
    ),
    Series(
        "9000039",
        "telex",
        "2611",
        12.1,
        45.3,
        60,
        13.2,
        38500,
        "hfo",
        640,
        88,
        3,
        _day(9, 7),
        {4: "position_typo"},
    ),
    Series(
        "9000027",
        "prose",
        "2607",
        36.2,
        -9.5,
        250,
        11.8,
        0,
        "vlsfo",
        910,
        110,
        0,
        _day(9, 11),
        {2: "missing_wind", 4: "consumption_high"},
    ),
    Series(
        "9000015",
        "form",
        "2605",
        1.3,
        104.1,
        300,
        12.9,
        51800,
        "vlsfo",
        700,
        84,
        8,
        _day(9, 15),
        {3: "imo_typo"},
    ),
    Series(
        "9000039",
        "telex",
        "2612",
        25.2,
        56.4,
        135,
        12.4,
        0,
        "hfo",
        505,
        70,
        4,
        _day(9, 19),
        {1: "speed_mismatch", 4: "date_wrong"},
    ),
    Series(
        "9000027",
        "prose",
        "2608",
        -33.9,
        18.3,
        30,
        12.2,
        48200,
        "vlsfo",
        260,
        62,
        2,
        _day(9, 23),
        {4: "consumption_explained"},
        2,
    ),
    Series(
        "9000015",
        "form",
        "2606",
        40.4,
        -73.8,
        80,
        13.0,
        0,
        "vlsfo",
        880,
        101,
        -4,
        _day(9, 27),
        {4: "consumption_high"},
    ),
    Series(
        "9000039",
        "telex",
        "2613",
        51.0,
        1.6,
        215,
        12.7,
        37400,
        "hfo",
        720,
        93,
        1,
        _day(10, 1),
        {2: "missing_wind", 4: "position_typo"},
    ),
]

FAULT_RULES = {
    "speed_mismatch": "SPEED_DISTANCE",
    "rob_jump": "ROB_CONTINUITY",
    "position_typo": "POSITION_JUMP",
    "missing_wind": "MISSING_FIELD",
    "consumption_high": "CONSUMPTION_RANGE",
    "imo_typo": "IMO_CHECK_DIGIT",
    "date_wrong": "TIME_GAP",
    "consumption_explained": None,  # trap: explained in remarks, must not raise a warning
}


def _coord(value: float) -> tuple[int, float, bool]:
    minutes = round(abs(value) * 60, 1)
    degrees = int(minutes // 60)
    return degrees, round(minutes - degrees * 60, 1), value >= 0


def _as_decimal(value: float) -> float:
    degrees, minutes, positive = _coord(value)
    result = degrees + minutes / 60
    return round(result if positive else -result, 4)


def _simulate(series: Series, vessel: VesselProfile, rng: random.Random) -> list[dict]:
    laden = series.cargo_mt > 0
    lat, lon = series.lat, series.lon
    rob_main, rob_mgo = float(series.rob_main), float(series.rob_mgo)
    when = series.start.replace(hour=12) - timedelta(hours=series.tz_hours)
    reports = []
    for index in range(REPORTS_PER_SERIES):
        hours = rng.choice([24.0, 24.0, 24.0, 23.0, 25.0])
        speed = series.speed_kn + rng.uniform(-0.3, 0.3)
        distance = round(speed * hours, 1)
        when = when + timedelta(hours=hours)
        course = math.radians(series.course_deg)
        lat += distance * math.cos(course) / 60
        lon += distance * math.sin(course) / (60 * math.cos(math.radians(lat)))
        mgo = round(vessel.aux_t_per_day * hours / 24 * rng.uniform(0.95, 1.05), 1)
        total = vessel.expected_consumption_t(speed, hours, laden) * rng.uniform(0.95, 1.08)
        main = round(total - mgo, 1)
        bunkered = 500.0 if series.bunkers_at == index else None
        rob_main = round(rob_main - main + (bunkered or 0.0), 1)
        rob_mgo = round(rob_mgo - mgo, 1)
        reports.append(
            {
                "vessel_name": vessel.name,
                "imo_number": vessel.imo,
                "voyage_number": series.voyage,
                "when": when,
                "latitude": lat,
                "longitude": lon,
                "distance_nm": distance,
                "steaming_hours": hours,
                "avg_speed_kn": round(distance / hours, 1),
                "me_rpm": round(40 + speed * 3.8),
                "wind_bf": rng.randint(2, 5),
                "sea_state": rng.randint(1, 4),
                "cargo_mt": series.cargo_mt,
                "main": main,
                "mgo": mgo,
                "rob_main": rob_main,
                "rob_mgo": rob_mgo,
                "bunkered": bunkered,
                "remarks": None,
            }
        )
    return reports


def _apply_fault(report: dict, fault: str) -> None:
    if fault == "speed_mismatch":
        report["avg_speed_kn"] = round(report["avg_speed_kn"] + 1.5, 1)
    elif fault == "rob_jump":
        report["rob_main"] = round(report["rob_main"] - 12.0, 1)
    elif fault == "position_typo":
        report["latitude"] += 3.0
    elif fault == "missing_wind":
        report["wind_bf"] = None
    elif fault == "imo_typo":
        report["imo_number"] = report["imo_number"][:6] + str(
            (int(report["imo_number"][6]) + 1) % 10
        )
    elif fault == "date_wrong":
        report["when"] += timedelta(days=1)
    elif fault in {"consumption_high", "consumption_explained"}:
        extra = round(report["main"] * 0.6, 1)
        report["main"] = round(report["main"] + extra, 1)
        report["rob_main"] = round(report["rob_main"] - extra, 1)
        if fault == "consumption_explained":
            report["wind_bf"], report["sea_state"] = 9, 7
            report["remarks"] = "Heavy weather, main engine load increased to keep steerage."


def _truth(report: dict, main_fuel: str) -> NoonReport:
    fuels: dict[str, float | None] = {}
    for fuel in ("hfo", "vlsfo", "mgo"):
        is_main, is_mgo = fuel == main_fuel, fuel == "mgo"
        fuels[f"consumption_{fuel}_t"] = (
            report["main"] if is_main else report["mgo"] if is_mgo else None
        )
        fuels[f"rob_{fuel}_t"] = (
            report["rob_main"] if is_main else report["rob_mgo"] if is_mgo else None
        )
        fuels[f"bunkered_{fuel}_t"] = report["bunkered"] if is_main else None
    return NoonReport(
        vessel_name=report["vessel_name"],
        imo_number=report["imo_number"],
        voyage_number=report["voyage_number"],
        report_datetime_utc=report["when"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        latitude=_as_decimal(report["latitude"]),
        longitude=_as_decimal(report["longitude"]),
        distance_nm=report["distance_nm"],
        steaming_hours=report["steaming_hours"],
        avg_speed_kn=report["avg_speed_kn"],
        me_rpm=float(report["me_rpm"]),
        wind_bf=report["wind_bf"],
        sea_state=report["sea_state"],
        cargo_mt=report["cargo_mt"],
        remarks=report["remarks"],
        **fuels,
    )


def _lat_lon(report: dict) -> tuple[tuple[int, float, str], tuple[int, float, str]]:
    deg_lat, min_lat, north = _coord(report["latitude"])
    deg_lon, min_lon, east = _coord(report["longitude"])
    return (deg_lat, min_lat, "N" if north else "S"), (deg_lon, min_lon, "E" if east else "W")


def _local(report: dict, tz: int) -> str:
    return (report["when"] + timedelta(hours=tz)).strftime("%d-%b-%Y %H%M")


def render_form(r: dict, series: Series) -> str:
    (la, lm, ns), (lo, om, ew) = _lat_lon(r)
    fuel = series.main_fuel.upper()
    lines = [
        f"VESSEL: MV {r['vessel_name']}",
        f"IMO: {r['imo_number']}",
        f"VOY: {r['voyage_number']}",
        f"DATE/TIME: {_local(r, series.tz_hours)} LT (UTC{series.tz_hours:+d})",
        f"POSN: {la:02d}-{lm:04.1f}{ns} {lo:03d}-{om:04.1f}{ew}",
        f"DIST (NM): {r['distance_nm']}",
        f"STMG HRS: {r['steaming_hours']}",
        f"AVG SPD (KTS): {r['avg_speed_kn']}",
        f"ME RPM: {r['me_rpm']}",
    ]
    wind = f"BF{r['wind_bf']} / " if r["wind_bf"] is not None else ""
    lines += [
        f"WIND/SEA: {wind}SS{r['sea_state']}",
        f"CARGO (MT): {r['cargo_mt']:.0f}",
        f"CONS {fuel} (MT): {r['main']}",
        f"CONS MGO (MT): {r['mgo']}",
        f"ROB {fuel} (MT): {r['rob_main']}",
        f"ROB MGO (MT): {r['rob_mgo']}",
    ]
    if r["bunkered"]:
        lines.append(f"BUNKERS RECEIVED {fuel} (MT): {r['bunkered']}")
    lines.append(f"REMARKS: {r['remarks'] or 'NIL'}")
    return "\n".join(lines)


def render_telex(r: dict, series: Series) -> str:
    (la, lm, ns), (lo, om, ew) = _lat_lon(r)
    fuel = series.main_fuel.upper()
    stamp = r["when"].strftime("%d%H%MZ %b %Y").upper()
    wind = f"WND {r['wind_bf']} " if r["wind_bf"] is not None else ""
    lines = [
        f"NOON RPT MT {r['vessel_name'].upper()} IMO {r['imo_number']} VOY {r['voyage_number']}",
        f"{stamp} POSN {la:02d}{lm:04.1f}{ns} {lo:03d}{om:04.1f}{ew}",
        f"DIST {r['distance_nm']}NM STMG {r['steaming_hours']}H AVSPD {r['avg_speed_kn']}KT "
        f"RPM {r['me_rpm']} {wind}SEA {r['sea_state']}",
        f"CGO {r['cargo_mt']:.0f}MT",
        f"CONS {fuel} {r['main']} MGO {r['mgo']} MT",
        f"ROB {fuel} {r['rob_main']} MGO {r['rob_mgo']} MT",
    ]
    if r["bunkered"]:
        lines.append(f"BUNKERS RCVD {fuel} {r['bunkered']} MT")
    lines.append(f"RMKS {(r['remarks'] or 'NIL').upper()}")
    return "\n".join(lines)


def _comma(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def _thousands(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def render_prose(r: dict, series: Series) -> str:
    (la, lm, ns), (lo, om, ew) = _lat_lon(r)
    fuel = series.main_fuel.upper()
    local = r["when"] + timedelta(hours=series.tz_hours)
    weather = (
        f"Wind Beaufort {r['wind_bf']}, sea state {r['sea_state']}."
        if r["wind_bf"] is not None
        else f"Sea state {r['sea_state']}."
    )
    cargo = (
        "We are in ballast, no cargo on board."
        if not r["cargo_mt"]
        else (f"Cargo on board {_thousands(r['cargo_mt'])} mt.")
    )
    text = (
        f"Good day,\n\nNoon report from {r['vessel_name']} (IMO {r['imo_number']}), voyage "
        f"{r['voyage_number']}. At {local:%H:%M} ship's time (UTC{series.tz_hours:+d}) on "
        f"{local.day} {local:%B %Y} we were in position {la}°{lm}'{ns}, {lo:03d}°{om}'{ew}. "
        f"Since the last report we covered {_comma(r['distance_nm'])} nautical miles in "
        f"{_comma(r['steaming_hours'])} hours, an average of {_comma(r['avg_speed_kn'])} knots, "
        f"main engine at {r['me_rpm']} rpm. {weather} {cargo}\n"
        f"Consumed since last report: {fuel} {_comma(r['main'])} mt and MGO {_comma(r['mgo'])} mt. "
        f"Remaining on board: {fuel} {_comma(r['rob_main'])} mt, MGO {_comma(r['rob_mgo'])} mt."
    )
    if r["bunkered"]:
        text += f"\nBunkers received during the period: {fuel} {_comma(r['bunkered'])} mt."
    if r["remarks"]:
        text += f"\nRemarks: {r['remarks']}"
    return text + "\n\nBest regards,\nMaster"


RENDERERS = {"form": render_form, "telex": render_telex, "prose": render_prose}


def generate_dataset(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    vessels = load_vessels()
    dataset = []
    for series_index, series in enumerate(SERIES):
        reports = _simulate(series, vessels[series.imo], rng)
        previous_id = None
        for index, report in enumerate(reports):
            fault = series.faults.get(index)
            if fault:
                _apply_fault(report, fault)
            report_id = f"s{series_index}r{index}"
            rule = FAULT_RULES.get(fault) if fault else None
            dataset.append(
                {
                    "id": report_id,
                    "series": series_index,
                    "style": series.style,
                    "previous_id": previous_id,
                    "fault": fault,
                    "expected_flags": [rule] if rule else [],
                    "text": RENDERERS[series.style](report, series),
                    "truth": _truth(report, series.main_fuel).model_dump(),
                }
            )
            previous_id = report_id
    return dataset


def write_dataset(path: Path = DATASET) -> int:
    dataset = generate_dataset()
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(dataset)


def load_dataset(path: Path = DATASET) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
