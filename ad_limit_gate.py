"""Resolve dated ad limits and reject plans that cite stale limit records.

Run the CSV gate after generating an output file with:
    python code/ad_limit_gate.py output.csv

Limit reasons are part of the decision: provisional, preliminary, superseded,
and next-booking language cannot establish the current signed/approved limit.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]

_SUPERSEDED = re.compile(r"\b(supersed\w*|replaced by|replaces)\b", re.IGNORECASE)
_PROVISIONAL = re.compile(
    r"\b(provisional|preliminary|unsigned|draft|earlier quote|first quote|initial order|initial request)\b",
    re.IGNORECASE,
)
_FUTURE_PROPOSAL = re.compile(
    r"\b(next booking proposal|next release|next allocation window|next roster refresh|"
    r"next flight|next placement|next pickup window|next review adds|next week adds|next cycle)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_CUE = re.compile(
    r"\b(next|proposals?|pending|planned|planning|tentative|estimates?|quotes?|quoted|will)\b",
    re.IGNORECASE,
)
_CURRENT = re.compile(
    r"\b(current|signed|updated operations approval|approved|approval|cleared|clearance|"
    r"confirmed)\b",
    re.IGNORECASE,
)


class AmbiguousLimitError(ValueError):
    """Raised when equally current rows disagree about the limit."""


class UnclearLimitError(ValueError):
    """Raised when the latest dated row has reason text needing agent review."""

    def __init__(self, row: Mapping[str, Any]):
        self.row = row
        super().__init__(
            f"{row.get('limit_id', '?')} reason needs agent review: "
            f"{row.get('reason') or '(empty reason)'}"
        )


def limit_status(limit: Mapping[str, Any], as_of: str) -> str:
    """Classify one row using both its dates and its reason text."""
    try:
        cutoff = date.fromisoformat(as_of)
        effective = date.fromisoformat(str(limit["effective_on"]))
        reported = date.fromisoformat(str(limit["reported_on"]))
    except (KeyError, TypeError, ValueError):
        return "invalid"

    if effective > cutoff or reported > cutoff:
        return "future"

    reason = str(limit.get("reason") or "")
    if _SUPERSEDED.search(reason):
        return "superseded"
    if _FUTURE_PROPOSAL.search(reason):
        return "future"
    if _PROVISIONAL.search(reason):
        return "provisional"
    if _AMBIGUOUS_CUE.search(reason):
        return "unclear"
    if _CURRENT.search(reason):
        return "current"
    return "unclear"


def resolve_current_limit(
    rows: Sequence[Mapping[str, Any]],
    scope_id: str,
    ad_id: str,
    as_of: str,
) -> Mapping[str, Any] | None:
    """Return the latest non-provisional, effective row for this exact pair."""
    candidates = [
        row for row in rows
        if row.get("scope_id") == scope_id
        and row.get("ad_id") == ad_id
        and limit_status(row, as_of) in {"current", "unclear"}
    ]
    if not candidates:
        return None

    latest_date = max((str(r["effective_on"]), str(r["reported_on"])) for r in candidates)
    latest = [
        r for r in candidates
        if (str(r["effective_on"]), str(r["reported_on"])) == latest_date
    ]
    unclear = [r for r in latest if limit_status(r, as_of) == "unclear"]
    if unclear:
        raise UnclearLimitError(unclear[0])
    material = {
        (r.get("max_spend_usd"), r.get("remaining_capacity"), r.get("reason"))
        for r in latest
    }
    if len(material) > 1:
        ids = ", ".join(sorted(str(r.get("limit_id", "?")) for r in latest))
        raise AmbiguousLimitError(f"conflicting current limit rows: {ids}")
    return sorted(latest, key=lambda r: str(r.get("limit_id", "")))[0]


def _json_array(value: Any, field: str) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value or "[]")
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError(f"{field} must be a JSON array of objects")
    return value


def validate_plan_limits(
    plan: Mapping[str, Any],
    limit_rows: Sequence[Mapping[str, Any]],
    as_of: str,
) -> list[str]:
    """Return gate failures for invalid limit references or over-cap allocations."""
    problems: list[str] = []
    limits_by_id = {str(row.get("limit_id")): row for row in limit_rows}
    limits_by_pair: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in limit_rows:
        limits_by_pair[(str(row.get("scope_id")), str(row.get("ad_id")))].append(row)

    try:
        allocations = _json_array(plan.get("allocations_json", []), "allocations_json")
        evidence = _json_array(plan.get("evidence_refs_json", []), "evidence_refs_json")
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        return [str(error)]

    cited_ids = {
        str(item.get("source_id"))
        for item in evidence
        if str(item.get("source_id", "")).lower().startswith("ad-limit_")
    }

    for limit_id in sorted(cited_ids):
        row = limits_by_id.get(limit_id)
        if row is None:
            problems.append(f"unknown limit reference {limit_id}")
            continue
        status = limit_status(row, as_of)
        if status != "current":
            if status == "unclear":
                problems.append(
                    f"REVIEW: {limit_id} reason needs agent review as of {as_of}: "
                    f"{row.get('reason') or '(empty reason)'}"
                )
            else:
                problems.append(f"{limit_id} is {status} as of {as_of}")
            continue
        try:
            current = resolve_current_limit(
                limit_rows, str(row["scope_id"]), str(row["ad_id"]), as_of
            )
        except UnclearLimitError as error:
            problems.append(f"REVIEW: {error}")
            continue
        except AmbiguousLimitError as error:
            problems.append(str(error))
            continue
        if current is None or str(current.get("limit_id")) != limit_id:
            current_id = str(current.get("limit_id")) if current else "none"
            problems.append(f"{limit_id} is not the current row; current row is {current_id}")

    for allocation in allocations:
        scope = allocation.get("scope") or {}
        if not isinstance(scope, dict):
            problems.append("allocation scope must be an object")
            continue
        scope_id = str(scope.get("scope_id", ""))
        ad_id = str(allocation.get("ad_variant_id", ""))
        pair_rows = limits_by_pair.get((scope_id, ad_id), [])
        if not pair_rows:
            continue
        try:
            current = resolve_current_limit(limit_rows, scope_id, ad_id, as_of)
        except UnclearLimitError as error:
            problems.append(f"REVIEW: {ad_id}/{scope_id}: {error}")
            continue
        except AmbiguousLimitError as error:
            problems.append(f"{ad_id}/{scope_id}: {error}")
            continue
        if current is None:
            problems.append(f"{ad_id}/{scope_id} has no current approved limit as of {as_of}")
            continue

        current_id = str(current.get("limit_id"))
        if len(pair_rows) > 1 and current_id not in cited_ids:
            problems.append(f"{ad_id}/{scope_id} must cite current limit {current_id}")

        cap = current.get("max_spend_usd")
        try:
            amount = float(allocation.get("allocation_usd"))
        except (TypeError, ValueError):
            problems.append(f"{ad_id}/{scope_id} has an invalid allocation amount")
            continue
        if cap is not None and amount > float(cap):
            problems.append(
                f"{ad_id}/{scope_id} allocates ${amount:g} above current cap ${float(cap):g}"
            )

    return problems


def _read_sqlite(path: Path, query: str) -> list[dict[str, Any]]:
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in connection.execute(query)]
    finally:
        connection.close()


def validate_output_file(output_path: Path) -> list[str]:
    request_paths = (
        ROOT / "dataset" / "marketing_requests.csv",
        ROOT / "dataset" / "sample_marketing_requests.csv",
    )
    scopes_path = ROOT / "dataset" / "case_scopes.sqlite"
    limits_path = ROOT / "dataset" / "ad_limits.sqlite"

    requests: dict[str, dict[str, str]] = {}
    for requests_path in request_paths:
        with requests_path.open(newline="", encoding="utf-8") as stream:
            requests.update({row["case_id"]: row for row in csv.DictReader(stream)})
    scopes = _read_sqlite(scopes_path, "SELECT scope_id, case_id FROM case_scopes")
    case_by_scope = {row["scope_id"]: row["case_id"] for row in scopes}
    limit_rows = _read_sqlite(limits_path, "SELECT * FROM ad_limits")

    failures: list[str] = []
    with output_path.open(newline="", encoding="utf-8") as stream:
        for plan in csv.DictReader(stream):
            case_id = plan.get("case_id", "")
            request = requests.get(case_id)
            if request is None:
                failures.append(f"{case_id}: no matching request")
                continue
            for allocation in _json_array(plan.get("allocations_json", "[]"), "allocations_json"):
                scope = allocation.get("scope") or {}
                scope_id = scope.get("scope_id") if isinstance(scope, dict) else None
                if scope_id and case_by_scope.get(scope_id) != case_id:
                    failures.append(f"{case_id}: scope {scope_id} belongs to another case")
            for problem in validate_plan_limits(plan, limit_rows, request["as_of"]):
                if problem.startswith("REVIEW:"):
                    failures.append(f"REVIEW: {case_id}: {problem.removeprefix('REVIEW: ')}")
                else:
                    failures.append(f"{case_id}: {problem}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Reject stale or over-cap ad-limit use.")
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "output.csv")
    args = parser.parse_args()
    failures = validate_output_file(args.output)
    if failures:
        for failure in failures:
            if failure.startswith("REVIEW:"):
                print(f"REVIEW {failure.removeprefix('REVIEW: ')}")
            else:
                print(f"REJECT {failure}")
        return 1
    print("PASS: no stale, unclear, or over-cap ad limits found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
