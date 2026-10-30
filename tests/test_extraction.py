"""Noon report tests. A scripted LLM keeps these free and deterministic."""

from types import SimpleNamespace

import pytest

from marcopilot.answering.llm import LLMResult, LLMUsage
from marcopilot.config import AppConfig, ExtractionConfig
from marcopilot.extraction.checks import check_report, great_circle_nm, parse_utc
from marcopilot.extraction.evaluate import (
    check_truth,
    field_matches,
    report_errors,
    score_flags,
    summarize_extraction,
)
from marcopilot.extraction.extractor import EXTRACTION_SYSTEM, extract_report
from marcopilot.extraction.generator import (
    DATASET,
    FAULT_RULES,
    SERIES,
    generate_dataset,
    load_dataset,
)
from marcopilot.extraction.schema import (
    LLMNoonReport,
    NoonReport,
    VesselProfile,
    find_vessel,
    imo_check_digit_ok,
    load_vessels,
)

LIMITS = ExtractionConfig()
VESSEL = VesselProfile(
    name="Test Ship",
    imo="9000015",
    ship_type="bulk_carrier",
    k_laden=0.0135,
    k_ballast=0.0105,
    aux_t_per_day=2.5,
)


def _report(**fields) -> NoonReport:
    base = dict(
        vessel_name="Test Ship",
        imo_number="9000015",
        voyage_number="1",
        report_datetime_utc="2026-10-16T10:00:00Z",
        latitude=35.0,
        longitude=20.0,
        distance_nm=300.0,
        steaming_hours=24.0,
        avg_speed_kn=12.5,
        me_rpm=88.0,
        wind_bf=4,
        sea_state=3,
        cargo_mt=50000.0,
        consumption_hfo_t=None,
        consumption_vlsfo_t=26.0,
        consumption_mgo_t=2.5,
        rob_hfo_t=None,
        rob_vlsfo_t=800.0,
        rob_mgo_t=90.0,
        bunkered_hfo_t=None,
        bunkered_vlsfo_t=None,
        bunkered_mgo_t=None,
        remarks=None,
    )
    base.update(fields)
    return NoonReport(**base)


def _rules(report, previous=None, vessel=VESSEL):
    return {f.rule for f in check_report(report, previous, vessel, LIMITS)}


# ------------------------------------------------------------------ individual rules


def test_clean_report_raises_nothing():
    assert _rules(_report()) == set()


def test_imo_check_digit():
    assert imo_check_digit_ok("9074729")  # published example
    assert imo_check_digit_ok("9000015")
    assert not imo_check_digit_ok("9000016")
    assert not imo_check_digit_ok("90000")
    assert "IMO_CHECK_DIGIT" in _rules(_report(imo_number="9000016"))


def test_speed_rule_uses_the_tolerance():
    assert "SPEED_DISTANCE" not in _rules(_report(avg_speed_kn=12.7))  # 12.5 computed
    assert "SPEED_DISTANCE" in _rules(_report(avg_speed_kn=13.0))


def test_rob_continuity_includes_bunkers():
    previous = _report(rob_vlsfo_t=826.0, rob_mgo_t=92.5)
    assert "ROB_CONTINUITY" not in _rules(_report(), previous)
    assert "ROB_CONTINUITY" in _rules(_report(rob_vlsfo_t=790.0), previous)
    received = _report(rob_vlsfo_t=1300.0, bunkered_vlsfo_t=500.0)
    assert "ROB_CONTINUITY" not in _rules(received, previous)


def test_high_consumption_is_a_warning_unless_explained():
    assert "CONSUMPTION_RANGE" in _rules(_report(consumption_vlsfo_t=60.0))
    explained = check_report(
        _report(consumption_vlsfo_t=60.0, remarks="Heavy weather"), None, VESSEL, LIMITS
    )
    assert [(f.rule, f.severity) for f in explained] == [("CONSUMPTION_EXPLAINED", "info")]


def test_low_consumption_is_also_flagged():
    assert "CONSUMPTION_RANGE" in _rules(_report(consumption_vlsfo_t=5.0))


def test_consumption_needs_a_vessel_profile():
    assert "CONSUMPTION_RANGE" not in _rules(_report(consumption_vlsfo_t=60.0), vessel=None)


def test_position_jump_and_time_gap_need_the_previous_report():
    previous = _report(latitude=30.0, report_datetime_utc="2026-10-15T10:00:00Z")
    assert "POSITION_JUMP" in _rules(_report(latitude=38.0), previous)
    moved = _report(latitude=35.0, longitude=20.0, distance_nm=300.0)
    start = _report(
        latitude=30.0, longitude=20.0, report_datetime_utc="2026-10-15T10:00:00Z", distance_nm=300.0
    )
    assert "POSITION_JUMP" not in _rules(moved, start)
    late = _report(report_datetime_utc="2026-10-17T10:00:00Z")
    assert "TIME_GAP" in _rules(late, _report(report_datetime_utc="2026-10-15T10:00:00Z"))
    assert "POSITION_JUMP" not in _rules(_report(latitude=38.0))


def test_impossible_values_are_range_errors():
    for bad in (
        {"latitude": 95.0},
        {"wind_bf": 14},
        {"steaming_hours": 30.0},
        {"rob_vlsfo_t": -3.0},
    ):
        assert "RANGE" in _rules(_report(**bad)), bad


def test_missing_required_field_is_named():
    flags = check_report(_report(wind_bf=None), None, VESSEL, LIMITS)
    assert any(f.rule == "MISSING_FIELD" and "wind_bf" in f.message for f in flags)


def test_great_circle_one_degree_of_latitude_is_sixty_miles():
    assert great_circle_nm(10, 20, 11, 20) == pytest.approx(60.04, abs=0.05)


def test_parse_utc():
    assert parse_utc("2026-10-16T10:00:00Z").hour == 10
    assert parse_utc("not a date") is None


# ------------------------------------------------------------------ dataset


def test_committed_dataset_matches_the_generator():
    assert load_dataset() == generate_dataset(), f"rerun marcopilot noon-generate ({DATASET})"


def test_dataset_is_balanced():
    rows = load_dataset()
    assert len(rows) == 40
    assert {r["style"] for r in rows} == {"form", "telex", "prose"}
    rules = {rule for r in rows for rule in r["expected_flags"]}
    assert rules == {rule for rule in FAULT_RULES.values() if rule}


def test_vessels_have_valid_imo_numbers():
    vessels = load_vessels()
    assert all(imo_check_digit_ok(imo) for imo in vessels)
    assert {s.imo for s in SERIES} <= set(vessels)


def test_rules_catch_every_injected_fault_on_ground_truth():
    rows = load_dataset()
    score = score_flags(rows, check_truth(rows, load_vessels(), LIMITS))
    assert (score.false_negative, score.false_positive) == (0, 0)
    assert score.true_positive >= 10


def test_traps_raise_no_action_flag():
    rows = {r["id"]: r for r in load_dataset()}
    flags = check_truth(list(rows.values()), load_vessels(), LIMITS)
    bunkering = next(r for r in rows.values() if r["truth"]["bunkered_vlsfo_t"])
    assert flags[bunkering["id"]] == []
    explained = next(r for r in rows.values() if r["fault"] == "consumption_explained")
    assert [f.severity for f in flags[explained["id"]]] == ["info"]


# ------------------------------------------------------------------ scoring


def test_field_matching_rules():
    assert field_matches("distance_nm", 300.0, 300.04)
    assert not field_matches("distance_nm", 300.0, 301.0)
    assert field_matches("latitude", 34.2083, 34.208)
    assert field_matches("vessel_name", "Kymata Aegean", "MV KYMATA AEGEAN")
    assert field_matches("report_datetime_utc", "2026-10-16T10:00:00Z", "2026-10-16T10:00:00+00:00")
    assert field_matches("remarks", "Heavy weather", "heavy seas")
    assert not field_matches("remarks", "Heavy weather", None)
    assert not field_matches("wind_bf", None, 4)  # a guessed value is an error


def test_report_errors_lists_wrong_fields():
    truth = _report().model_dump()
    assert report_errors(truth, _report(avg_speed_kn=13.0, wind_bf=None)) == [
        "avg_speed_kn",
        "wind_bf",
    ]


def test_failed_extraction_counts_as_wrong():
    row = {"id": "a", "style": "form", "truth": _report().model_dump()}
    summary = summarize_extraction([row], {"a": None})
    assert summary.failed == 1 and summary.fields_correct == 0


# ------------------------------------------------------------------ extractor


class ScriptedExtractor:
    name = "scripted"

    def __init__(self, report):
        self.report = report
        self.user = ""

    def structured(self, system, user, schema, effort):
        self.user = user
        stop = "end_turn" if self.report else "refusal"
        data = LLMNoonReport.from_report(self.report) if self.report else None
        return LLMResult(data, stop, LLMUsage(100, 50), "scripted")


def test_extractor_flags_what_the_report_says():
    provider = ScriptedExtractor(_report(avg_speed_kn=14.0))
    result = extract_report("raw text", provider, AppConfig(), None, {VESSEL.imo: VESSEL})
    assert result.report.avg_speed_kn == 14.0  # kept as stated, not corrected
    assert "SPEED_DISTANCE" in {f.rule for f in result.flags}
    assert "<noon_report>\nraw text\n</noon_report>" in provider.user


def test_extraction_failure_returns_no_report():
    result = extract_report("text", ScriptedExtractor(None), AppConfig(), None, {})
    assert result.report is None and result.stop_reason == "refusal"


def test_prompt_forbids_repairing_values():
    assert "Never correct" in EXTRACTION_SYSTEM and "Never guess" in EXTRACTION_SYSTEM


def test_llm_schema_is_closed_and_every_field_is_required():
    schema = LLMNoonReport.model_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(LLMNoonReport.model_fields)


def _union_parameters(node) -> int:
    if isinstance(node, list):
        return sum(_union_parameters(item) for item in node)
    if not isinstance(node, dict):
        return 0
    own = 1 if "anyOf" in node or isinstance(node.get("type"), list) else 0
    return own + sum(_union_parameters(value) for value in node.values())


def test_llm_schema_stays_within_the_api_union_limit():
    # The API rejects schemas with more than 16 nullable or union-typed parameters.
    assert _union_parameters(LLMNoonReport.model_json_schema()) <= 16


def test_llm_report_round_trip_keeps_every_field():
    for row in load_dataset():
        report = NoonReport.model_validate(row["truth"])
        assert LLMNoonReport.from_report(report).to_report() == report


def test_vessel_lookup_by_imo_then_name():
    vessels = {VESSEL.imo: VESSEL}
    assert find_vessel(_report(), vessels) is VESSEL
    typo = _report(imo_number="9000016", vessel_name="MV Test Ship")
    assert find_vessel(typo, vessels) is VESSEL
    assert find_vessel(_report(imo_number=None, vessel_name=None), vessels) is None


def test_consumption_total_ignores_unstated_fuels():
    assert _report().total_consumption_t == pytest.approx(28.5)
    assert (
        SimpleNamespace(
            value=_report(consumption_vlsfo_t=None, consumption_mgo_t=None).total_consumption_t
        ).value
        is None
    )
