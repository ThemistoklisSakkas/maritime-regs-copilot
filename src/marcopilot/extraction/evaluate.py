"""Measure extraction accuracy and flag quality on the synthetic noon reports."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from marcopilot.config import AppConfig, ExtractionConfig
from marcopilot.extraction.checks import Flag, check_report, parse_utc
from marcopilot.extraction.schema import NoonReport, VesselProfile, find_vessel

NUMERIC_TOLERANCE = 0.051
POSITION_TOLERANCE = 0.002  # decimal degrees, about 0.1 arc minute
BLOCKING = {"error", "warning"}  # info flags need no action, so they are not alarms


def _ship_name(name: str) -> str:
    return re.sub(r"^(m/?v|m/?t)\s+", "", name.strip().lower())


def field_matches(name: str, truth, value) -> bool:
    if truth is None or value is None:
        return truth is None and value is None
    if name == "remarks":
        return True  # free text: only its presence is scored
    if name == "report_datetime_utc":
        return parse_utc(truth) == parse_utc(value)
    if name == "vessel_name":
        return _ship_name(truth) == _ship_name(value)
    if isinstance(truth, str):
        return truth.strip().lower() == str(value).strip().lower()
    tolerance = POSITION_TOLERANCE if name in {"latitude", "longitude"} else NUMERIC_TOLERANCE
    return abs(float(truth) - float(value)) <= tolerance


def report_errors(truth: dict, report: NoonReport) -> list[str]:
    extracted = report.model_dump()
    return [name for name in truth if not field_matches(name, truth[name], extracted[name])]


def active_rules(flags: list[Flag]) -> set[str]:
    return {f.rule for f in flags if f.severity in BLOCKING}


@dataclass
class FlagScore:
    true_positive: int
    false_positive: int
    false_negative: int
    clean_reports: int
    clean_reports_flagged: int
    missed: list[str]
    spurious: list[str]

    @property
    def precision(self) -> float:
        raised = self.true_positive + self.false_positive
        return self.true_positive / raised if raised else float("nan")

    @property
    def recall(self) -> float:
        expected = self.true_positive + self.false_negative
        return self.true_positive / expected if expected else float("nan")


def score_flags(rows: list[dict], flags_by_id: dict[str, list[Flag]]) -> FlagScore:
    tp = fp = fn = clean = clean_flagged = 0
    missed, spurious = [], []
    for row in rows:
        expected, raised = set(row["expected_flags"]), active_rules(flags_by_id.get(row["id"], []))
        tp += len(expected & raised)
        fp += len(raised - expected)
        fn += len(expected - raised)
        missed += [f"{row['id']}:{rule}" for rule in sorted(expected - raised)]
        spurious += [f"{row['id']}:{rule}" for rule in sorted(raised - expected)]
        if not expected:
            clean += 1
            clean_flagged += bool(raised)
    return FlagScore(tp, fp, fn, clean, clean_flagged, missed, spurious)


def check_truth(
    rows: list[dict], vessels: dict[str, VesselProfile], limits: ExtractionConfig
) -> dict[str, list[Flag]]:
    """Run the checks on the ground truth: tests the rules alone, with a perfect extraction."""
    reports = {row["id"]: NoonReport.model_validate(row["truth"]) for row in rows}
    flags = {}
    for row in rows:
        report = reports[row["id"]]
        previous = reports.get(row["previous_id"])
        flags[row["id"]] = check_report(report, previous, find_vessel(report, vessels), limits)
    return flags


@dataclass
class ExtractionSummary:
    reports: int
    failed: int
    fields_total: int
    fields_correct: int
    perfect_reports: int
    by_style: dict[str, tuple[int, int]]  # style -> (correct fields, total fields)
    wrong_fields: Counter
    wrong_examples: list[str]

    @property
    def field_accuracy(self) -> float:
        return self.fields_correct / self.fields_total if self.fields_total else float("nan")


def summarize_extraction(rows: list[dict], reports: dict[str, NoonReport | None]):
    per_report = len(NoonReport.model_fields)
    correct = perfect = failed = 0
    by_style: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    wrong: Counter = Counter()
    examples: list[str] = []
    for row in rows:
        report = reports.get(row["id"])
        by_style[row["style"]][1] += per_report
        if report is None:
            failed += 1
            continue
        errors = report_errors(row["truth"], report)
        wrong.update(errors)
        examples += [f"{row['id']}.{name}" for name in errors]
        correct += per_report - len(errors)
        by_style[row["style"]][0] += per_report - len(errors)
        perfect += not errors
    return ExtractionSummary(
        reports=len(rows),
        failed=failed,
        fields_total=per_report * len(rows),
        fields_correct=correct,
        perfect_reports=perfect,
        by_style={style: (c, t) for style, (c, t) in by_style.items()},
        wrong_fields=wrong,
        wrong_examples=examples,
    )


def run_extraction(rows: list[dict], provider, config: AppConfig, vessels, progress=print):
    """Extract every report in order; each report is checked against the previous EXTRACTED one."""
    from marcopilot.answering.llm import LLMUsage
    from marcopilot.extraction.extractor import extract_report

    reports: dict[str, NoonReport | None] = {}
    flags: dict[str, list[Flag]] = {}
    usage = LLMUsage()
    for number, row in enumerate(rows, start=1):
        previous = reports.get(row["previous_id"])
        result = extract_report(row["text"], provider, config, previous, vessels)
        reports[row["id"]], flags[row["id"]] = result.report, result.flags
        usage = usage + result.usage
        progress(f"{number}/{len(rows)} {row['id']} {row['style']} {result.stop_reason}")
    return reports, flags, usage
