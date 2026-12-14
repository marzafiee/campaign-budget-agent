"""Run the real routed pipeline on the 37 worked samples and compare fields."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from agent import configured_model, deterministic_fallback_plan
from gemini_runtime import (
    get_gemini_request_count,
    is_daily_quota_exhausted,
    reset_gemini_request_state,
)
from main import run_smart_routed_case
from tools import build_case_dossier


SAMPLE_REQUESTS = ROOT / "dataset" / "sample_marketing_requests.csv"
SAMPLE_OUTPUT = ROOT / "dataset" / "sample_output.csv"
TRACE_DIR = ROOT / "traces" / "sample_evaluation"
REPORT_PATH = ROOT / "traces" / "sample_evaluation_report.json"
BASELINE_ALLOCATION_MATCHES = 28


def _json_array(value: str | list[Any]) -> list[Any]:
    result = json.loads(value) if isinstance(value, str) else value
    if not isinstance(result, list):
        raise ValueError("expected a JSON array")
    return result


def _allocation_signature(plan: dict[str, Any]) -> tuple[tuple[str, str, float], ...]:
    allocations = _json_array(plan["allocations_json"])
    totals: dict[tuple[str, str], float] = defaultdict(float)
    for row in allocations:
        pair = (str(row["ad_variant_id"]), str(row["scope"]["scope_id"]))
        totals[pair] += float(row["allocation_usd"])
    return tuple(sorted((ad_id, scope_id, round(amount, 2)) for (ad_id, scope_id), amount in totals.items()))


def _metric_status_signature(plan: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    rows = _json_array(plan["decision_metrics_json"])
    result = []
    for row in rows:
        primary = row.get("primary") or {}
        secondary = row.get("secondary") or {}
        result.append((
            str(row.get("ad_variant_id", "")),
            str((row.get("scope") or {}).get("scope_id", "")),
            str(primary.get("name", "")),
            str(secondary.get("name", "")),
            primary.get("status"),
            secondary.get("status"),
        ))
    return tuple(sorted(result))


def _meets_limit_signature(plan: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    rows = _json_array(plan["decision_metrics_json"])
    result = []
    for row in rows:
        secondary = row.get("secondary") or {}
        result.append((
            str(row.get("ad_variant_id", "")),
            str((row.get("scope") or {}).get("scope_id", "")),
            str(secondary.get("name", "")),
            secondary.get("meets_limit"),
        ))
    return tuple(sorted(result))


def _unallocated(plan: dict[str, Any]) -> float:
    value = plan["unallocated_budget_usd"]
    return float(value)


def _compare_one(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, bool]:
    actual_creatives = _json_array(actual["creative_recommendations_json"])
    expected_creatives = _json_array(expected["creative_recommendations_json"])
    actual_comparisons = _json_array(actual["comparisons_json"])
    expected_comparisons = _json_array(expected["comparisons_json"])
    return {
        "allocations_match": _allocation_signature(actual) == _allocation_signature(expected),
        "unallocated_match": math.isclose(_unallocated(actual), _unallocated(expected), abs_tol=0.01),
        "metric_statuses_match": _metric_status_signature(actual) == _metric_status_signature(expected),
        "meets_limit_match": _meets_limit_signature(actual) == _meets_limit_signature(expected),
        "creative_recs_expected": bool(expected_creatives),
        "creative_recs_present": bool(actual_creatives),
        "creative_presence_match": bool(actual_creatives) == bool(expected_creatives),
        "comparisons_expected": bool(expected_comparisons),
        "comparisons_present": bool(actual_comparisons),
        "comparison_presence_match": bool(actual_comparisons) == bool(expected_comparisons),
    }


def _counts(per_case: dict[str, dict[str, bool]], ids: list[str]) -> dict[str, int]:
    fields = (
        "allocations_match", "unallocated_match", "metric_statuses_match",
        "meets_limit_match", "creative_presence_match", "comparison_presence_match",
    )
    totals = {field: sum(bool(per_case[case_id][field]) for case_id in ids) for field in fields}
    totals["creative_recs_present_when_expected"] = sum(
        per_case[case_id]["creative_recs_present"]
        for case_id in ids if per_case[case_id]["creative_recs_expected"]
    )
    totals["creative_recs_expected"] = sum(
        per_case[case_id]["creative_recs_expected"] for case_id in ids
    )
    totals["comparisons_present_when_expected"] = sum(
        per_case[case_id]["comparisons_present"]
        for case_id in ids if per_case[case_id]["comparisons_expected"]
    )
    totals["comparisons_expected"] = sum(
        per_case[case_id]["comparisons_expected"] for case_id in ids
    )
    return totals


def run_evaluation() -> dict[str, Any]:
    # This evaluator is the only code path that reads the worked output file.
    with SAMPLE_REQUESTS.open(encoding="utf-8", newline="") as stream:
        requests = list(csv.DictReader(stream))
    with SAMPLE_OUTPUT.open(encoding="utf-8", newline="") as stream:
        expected_rows = {row["case_id"]: row for row in csv.DictReader(stream)}
    try:
        previous_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        previous_report = {}
    if not requests or len(expected_rows) != len(requests):
        raise RuntimeError("SampleInputCoverageError")

    baseline_plans: dict[str, dict[str, Any]] = {}
    for request in requests:
        dossier = build_case_dossier(request["case_id"])
        plan, _ = deterministic_fallback_plan(dossier)
        baseline_plans[request["case_id"]] = plan

    reset_gemini_request_state()
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    actual_plans: dict[str, dict[str, Any]] = {}
    route_counts: Counter[str] = Counter()
    for request in requests:
        case_id = request["case_id"]
        plan, route = run_smart_routed_case(
            case_id,
            traces_dir=TRACE_DIR,
            use_audited_routes=False,
        )
        actual_plans[case_id] = plan
        route_counts["routed_cases" if route["routed"] else "fallback_cases"] += 1
        if route["fallback"] and route["routed"]:
            route_counts["agent_fallback_cases"] += 1
        print(
            f"Completed {case_id}: routed={route['routed']} fallback={route['fallback']} "
            f"requests_used={get_gemini_request_count()}",
            flush=True,
        )

    ids = [request["case_id"] for request in requests]
    actual_results = {
        case_id: _compare_one(actual_plans[case_id], expected_rows[case_id])
        for case_id in ids
    }
    baseline_results = {
        case_id: _compare_one(baseline_plans[case_id], expected_rows[case_id])
        for case_id in ids
    }
    actual_counts = _counts(actual_results, ids)
    baseline_counts = _counts(baseline_results, ids)
    report = {
        "cases": len(ids),
        "model": configured_model(),
        "routed_cases": route_counts["routed_cases"],
        "fallback_cases": route_counts["fallback_cases"],
        "agent_fallback_cases": route_counts["agent_fallback_cases"],
        "requests_used": get_gemini_request_count(),
        "last_run": previous_report.get("pipeline"),
        "last_run_requests_used": previous_report.get("requests_used"),
        "daily_quota_exhausted": is_daily_quota_exhausted(),
        "baseline_expected_allocation_matches": BASELINE_ALLOCATION_MATCHES,
        "baseline": baseline_counts,
        "pipeline": actual_counts,
        "per_case": {
            case_id: {
                "actual": actual_results[case_id],
                "fallback": baseline_results[case_id],
            }
            for case_id in ids
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _print_counts(report)
    return report


def _print_counts(report: dict[str, Any]) -> None:
    baseline = report["baseline"]
    pipeline = report["pipeline"]
    rows = [
        ("Allocations exact (order ignored)", "allocations_match", 37),
        ("Unallocated budget", "unallocated_match", 37),
        ("Metric statuses", "metric_statuses_match", 37),
        ("Secondary meets_limit", "meets_limit_match", 37),
        ("Creative recs present when expected", "creative_recs_present_when_expected", baseline["creative_recs_expected"]),
        ("Comparisons present when expected", "comparisons_present_when_expected", baseline["comparisons_expected"]),
    ]
    print(f"Model: {report['model']}")
    print(f"Cases: {report['cases']} | routed: {report['routed_cases']} | fallback: {report['fallback_cases']} | agent fallback: {report['agent_fallback_cases']}")
    print(f"Requests used: {report['requests_used']} | daily quota exhausted: {report['daily_quota_exhausted']}")
    last_run = report.get("last_run") or {}
    print(f"{'Field':40} {'Fallback':>12} {'Last run':>12} {'This run':>12}")
    for label, key, _denominator in rows:
        if key == "creative_recs_present_when_expected":
            base = f"{baseline[key]}/{baseline['creative_recs_expected']}"
            previous = f"{last_run.get(key, 0)}/{last_run.get('creative_recs_expected', baseline['creative_recs_expected'])}"
            current = f"{pipeline[key]}/{pipeline['creative_recs_expected']}"
        elif key == "comparisons_present_when_expected":
            base = f"{baseline[key]}/{baseline['comparisons_expected']}"
            previous = f"{last_run.get(key, 0)}/{last_run.get('comparisons_expected', baseline['comparisons_expected'])}"
            current = f"{pipeline[key]}/{pipeline['comparisons_expected']}"
        else:
            base = f"{baseline[key]}/37"
            previous = f"{last_run.get(key, 0)}/37"
            current = f"{pipeline[key]}/37"
        print(f"{label:40} {base:>12} {previous:>12} {current:>12}")
    print(f"Requests used: fallback 0 | last run {report.get('last_run_requests_used', 'n/a')} | this run {report['requests_used']}")
    print(
        "Allocation baseline requested by user: "
        f"{report['baseline_expected_allocation_matches']}/37; "
        f"recomputed fallback: {baseline['allocations_match']}/37."
    )
    print(f"Detailed report: {REPORT_PATH}")


if __name__ == "__main__":
    run_evaluation()
