"""Run the scored requests using audited smart routing and a validated fallback."""

from __future__ import annotations

import csv
import json
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from agent import (
    _request_requires_comparison,
    configured_model,
    deterministic_fallback_plan,
    run_case,
    validate_submitted_plan,
)
from gemini_runtime import (
    get_gemini_request_count,
    is_daily_quota_exhausted,
    reset_gemini_request_state,
    set_run_deadline,
)
from tools import REPO_ROOT, build_case_dossier


load_dotenv(REPO_ROOT / ".env", override=False)

REQUESTS_PATH = REPO_ROOT / "dataset" / "marketing_requests.csv"
ROUTING_PATH = Path(__file__).resolve().with_name("smart_routing.json")
OUTPUT_PATH = REPO_ROOT / "output.csv"
FALLBACK_OUTPUT_PATH = REPO_ROOT / "output_fallback.csv"
TRACES_PATH = REPO_ROOT / "traces"
OUTPUT_FIELDS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_FIELDS = {
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _read_routed_cases() -> tuple[set[str], dict[str, list[str]]]:
    try:
        config = json.loads(ROUTING_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("SmartRoutingConfigUnavailableError") from error
    criteria = config.get("criteria")
    if not isinstance(criteria, dict):
        raise RuntimeError("SmartRoutingConfigInvalidError")
    reasons: dict[str, list[str]] = {}
    for reason, record in criteria.items():
        case_ids = record.get("case_ids", []) if isinstance(record, dict) else []
        for case_id in case_ids:
            reasons.setdefault(str(case_id), []).append(str(reason))
    configured_ids = set(str(case_id) for case_id in config.get("model_required_case_ids", []))
    if configured_ids and configured_ids != set(reasons):
        raise RuntimeError("SmartRoutingCaseListMismatchError")
    return configured_ids or set(reasons), reasons


def _output_row(case_id: str, plan: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"case_id": case_id}
    for field in OUTPUT_FIELDS[1:]:
        value = plan[field]
        row[field] = (
            json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if field in JSON_FIELDS
            else value
        )
    return row


def _write_output_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=output_path.parent,
        suffix=".tmp", delete=False,
    ) as stream:
        temp_path = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(output_path)


def _read_fallback_seed(request_ids: list[str]) -> list[dict[str, Any]]:
    with FALLBACK_OUTPUT_PATH.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != OUTPUT_FIELDS:
            raise RuntimeError("FallbackHeaderMismatchError")
        rows = list(reader)
    if [row.get("case_id") for row in rows] != request_ids:
        raise RuntimeError("FallbackCaseCoverageError")
    for row in rows:
        for field in JSON_FIELDS:
            value = json.loads(row[field])
            if not isinstance(value, list):
                raise RuntimeError("FallbackJSONShapeError")
    return rows


def _write_trace(trace: dict[str, Any], case_id: str) -> None:
    TRACES_PATH.mkdir(parents=True, exist_ok=True)
    target = TRACES_PATH / f"{case_id}.json"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=TRACES_PATH,
        suffix=".tmp", delete=False,
    ) as stream:
        temp_path = Path(stream.name)
        json.dump(trace, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    temp_path.replace(target)


def _fallback_trace(
    case_id: str,
    model: str,
    plan: dict[str, Any],
    filters: dict[str, int],
    gate_errors: list[str],
    reason: str,
    request_count: int = 0,
    traces_dir: Path = TRACES_PATH,
) -> None:
    trace = {
        "case_id": case_id,
        "model": model,
        "provider": "Google Gemini API",
        "started_at": _utc_now(),
        "finished_at": _utc_now(),
        "status": "completed_with_fallback",
        "fallback": True,
        "fallback_reason": reason,
        "request_count": request_count,
        "api_attempts": 0,
        "token_counts": {
            "input_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
            "total_tokens": 0,
            "model_responses": 0,
        },
        "fallback_filter_counts": filters,
        "fallback_gate_errors": gate_errors,
        "plan": plan,
    }
    traces_dir.mkdir(parents=True, exist_ok=True)
    target = traces_dir / f"{case_id}.json"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=traces_dir,
        suffix=".tmp", delete=False,
    ) as stream:
        temp_path = Path(stream.name)
        json.dump(trace, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    temp_path.replace(target)


def _dynamic_route_reasons(dossier: dict[str, Any], gate_errors: list[str]) -> list[str]:
    request = dossier.get("request", {})
    question = str(request.get("question") or "")
    normalized = re.sub(r"\btest[- ]mode\b|\btest drives?\b", "", question, flags=re.I)
    reasons: list[str] = []

    creative_context = bool(re.search(
        r"\b(creative|artwork|headline|copy|opening|call to action|cta|visible)\b",
        normalized,
        flags=re.I,
    ))
    creative_action = bool(re.search(
        r"\b(what exactly should|what should|what to keep|what to change|what to show|"
        r"should .{0,100}(lead|appear|show|remain)|recommend|recommendation|suggest|"
        r"make a new|create a new|keep visible|remain in the artwork)\b",
        normalized,
        flags=re.I,
    ))
    if creative_context and creative_action:
        reasons.append("creative_recommendation")
    if _request_requires_comparison(normalized):
        reasons.append("test_or_comparison")
    if any(
        pair.get("current_limit_status") in {"unclear", "ambiguous"}
        for pair in dossier.get("ad_scope_evidence", [])
    ):
        reasons.append("review_limit")
    if gate_errors:
        reasons.append("fallback_gate_failure")
    return list(dict.fromkeys(reasons))


def run_smart_routed_case(
    case_id: str,
    *,
    traces_dir: Path = TRACES_PATH,
    use_audited_routes: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one case through the same agent/fallback route used by the submission."""
    model = configured_model()
    _read_routed_cases()  # Fail early if the audited scored-request config is invalid.
    dossier = build_case_dossier(case_id)
    fallback_plan, filter_counts = deterministic_fallback_plan(dossier)
    fallback_errors = validate_submitted_plan(
        fallback_plan,
        dossier,
        set(dossier.get("source_ids", [])),
        require_request_outputs=False,
    )
    if use_audited_routes:
        configured_ids, configured_reasons = _read_routed_cases()
    else:
        configured_ids, configured_reasons = set(), {}
    if use_audited_routes and case_id in configured_ids:
        reasons = list(configured_reasons.get(case_id, []))
    else:
        reasons = _dynamic_route_reasons(dossier, fallback_errors)
    if fallback_errors and "fallback_gate_failure" not in reasons:
        reasons.append("fallback_gate_failure")

    if is_daily_quota_exhausted():
        _fallback_trace(
            case_id, model, fallback_plan, filter_counts, fallback_errors,
            "daily_quota_exhausted", traces_dir=traces_dir,
        )
        return fallback_plan, {
            "routed": False,
            "fallback": True,
            "reason": "daily_quota_exhausted",
            "route_reasons": reasons,
        }

    if reasons:
        plan = run_case(
            case_id,
            traces_dir=traces_dir,
            routing_reason=", ".join(sorted(set(reasons))),
            engine_plan=fallback_plan,
        )
        trace_path = traces_dir / f"{case_id}.json"
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        return plan, {
            "routed": True,
            "fallback": bool(trace.get("fallback")),
            "reason": ", ".join(sorted(set(reasons))),
        }

    _fallback_trace(
        case_id, model, fallback_plan, filter_counts, fallback_errors,
        "smart_route_not_triggered", traces_dir=traces_dir,
    )
    return fallback_plan, {
        "routed": False,
        "fallback": True,
        "reason": "smart_route_not_triggered",
        "route_reasons": [],
    }


def run_smart_routed_submission(
    *,
    requests_path: Path = REQUESTS_PATH,
    output_path: Path = OUTPUT_PATH,
    wall_clock_limit_seconds: float = 20 * 60,
) -> dict[str, Any]:
    """Seed all rows with validated fallbacks, then atomically replace completed agent rows."""
    load_dotenv(REPO_ROOT / ".env", override=False)
    model = configured_model()
    routed_ids, route_reasons = _read_routed_cases()
    with requests_path.open(encoding="utf-8", newline="") as stream:
        requests = list(csv.DictReader(stream))
    if not requests:
        raise RuntimeError("NoRequestsError")

    run_started = _utc_now()
    monotonic_start = time.monotonic()
    deadline = monotonic_start + wall_clock_limit_seconds
    reset_gemini_request_state()
    set_run_deadline(deadline)
    run_request_start = get_gemini_request_count()
    request_ids = [str(request["case_id"]) for request in requests]

    # Make a complete valid submission visible before doing any model work.
    output_rows = _read_fallback_seed(request_ids)
    _write_output_rows(output_path, output_rows)

    # Rebuild and gate-check each local engine plan, then use it as the fallback
    # seed and write a trace for every scored case before model routing starts.
    output_by_id = {row["case_id"]: row for row in output_rows}
    fallbacks: dict[str, tuple[dict[str, Any], dict[str, int], dict[str, Any], list[str]]] = {}
    routed_ids, route_reasons = _read_routed_cases()
    for request in requests:
        case_id = request["case_id"]
        dossier = build_case_dossier(case_id)
        plan, filters = deterministic_fallback_plan(dossier)
        errors = validate_submitted_plan(
            plan, dossier, set(dossier.get("source_ids", [])), require_request_outputs=False,
        )
        if errors:
            raise RuntimeError(f"FallbackGateRejected:{case_id}:{'; '.join(errors)}")
        fallbacks[case_id] = (plan, filters, dossier, errors)
        output_by_id[case_id] = _output_row(case_id, plan)
        reason = "agent_pending_validated_fallback" if case_id in routed_ids else "smart_route_not_triggered"
        _fallback_trace(case_id, model, plan, filters, errors, reason)
    output_rows = [output_by_id[case_id] for case_id in request_ids]
    _write_output_rows(output_path, output_rows)

    routed_count = len(routed_ids.intersection(request_ids))
    agent_fallback_count = 0
    agent_completed_count = 0
    processed_routed = 0
    processed_routed_ids: set[str] = set()
    deadline_reached = False
    daily_quota_stopped = False

    for request in requests:
        case_id = request["case_id"]
        if case_id not in routed_ids:
            continue
        if time.monotonic() >= deadline:
            deadline_reached = True
            break
        if is_daily_quota_exhausted():
            daily_quota_stopped = True
            break
        try:
            plan, route = run_smart_routed_case(
                case_id, traces_dir=TRACES_PATH, use_audited_routes=True,
            )
            if not route.get("fallback"):
                agent_completed_count += 1
            else:
                agent_fallback_count += 1
        except Exception as error:
            plan, filters, _dossier, errors = fallbacks[case_id]
            _fallback_trace(
                case_id, model, plan, filters, errors,
                f"agent_exception_{type(error).__name__}",
                request_count=get_gemini_request_count() - run_request_start,
            )
        output_by_id[case_id] = _output_row(case_id, plan)
        output_rows = [output_by_id[known_id] for known_id in request_ids]
        _write_output_rows(output_path, output_rows)
        processed_routed += 1
        processed_routed_ids.add(case_id)

    if time.monotonic() >= deadline:
        deadline_reached = True
    if is_daily_quota_exhausted():
        daily_quota_stopped = True
    if deadline_reached or daily_quota_stopped:
        reason = "wall_clock_deadline_fallback" if deadline_reached else "daily_quota_exhausted"
        for request in requests:
            case_id = request["case_id"]
            if case_id in routed_ids and case_id not in processed_routed_ids:
                plan, filters, _dossier, errors = fallbacks[case_id]
                _fallback_trace(case_id, model, plan, filters, errors, reason)
        output_rows = [output_by_id[case_id] for case_id in request_ids]
        _write_output_rows(output_path, output_rows)

    summary = {
        "started_at": run_started,
        "finished_at": _utc_now(),
        "model": model,
        "cases": len(output_rows),
        "routed_cases": routed_count,
        "fallback_cases": len(output_rows) - agent_completed_count,
        "agent_fallback_cases": agent_fallback_count,
        "processed_routed_cases": processed_routed,
        "wall_clock_limit_seconds": wall_clock_limit_seconds,
        "elapsed_seconds": round(time.monotonic() - monotonic_start, 2),
        "wall_clock_deadline_reached": deadline_reached,
        "daily_quota_stopped_model_calls": daily_quota_stopped,
        "daily_quota_exhausted": is_daily_quota_exhausted(),
        "requests_used": get_gemini_request_count() - run_request_start,
        "output_path": str(output_path),
    }
    TRACES_PATH.mkdir(parents=True, exist_ok=True)
    (TRACES_PATH / "smart_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


if __name__ == "__main__":
    print(json.dumps(run_smart_routed_submission(), ensure_ascii=False, indent=2))
