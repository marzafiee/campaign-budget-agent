"""Read-only campaign evidence tools.

Each tool returns a JSON-serializable object. Every evidence record carries a
source_id so plans can cite the underlying request, scope, delivery, or report.
Date-filtered tools use reported_on <= as_of; delivery evidence also excludes
deliveries after the cutoff. Ad limits include every row reported by as_of,
including future-effective proposals, so the agent can judge the full reason.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"


def _validate_as_of(as_of: str) -> str:
    try:
        date.fromisoformat(as_of)
    except (TypeError, ValueError) as error:
        raise ValueError(f"as_of must be an ISO date, got {as_of!r}") from error
    return as_of


def _read_sqlite(filename: str, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    path = DATASET_DIR / filename
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in connection.execute(query, params)]
    finally:
        connection.close()


def _read_csv(filename: str) -> list[dict[str, str]]:
    with (DATASET_DIR / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _requests() -> dict[str, dict[str, str]]:
    requests: dict[str, dict[str, str]] = {}
    for filename in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        requests.update({row["case_id"]: row for row in _read_csv(filename)})
    return requests


def _case_scopes(case_id: str) -> list[dict[str, Any]]:
    scopes = _read_sqlite(
        "case_scopes.sqlite",
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (case_id,),
    )
    if not scopes:
        raise ValueError(f"unknown case_id {case_id}")
    return scopes


def _scope_filter(
    scopes: list[dict[str, Any]], scope_id: str | None
) -> list[dict[str, Any]]:
    if scope_id is None:
        return scopes
    matching = [scope for scope in scopes if scope["scope_id"] == scope_id]
    if not matching:
        raise ValueError(f"scope_id {scope_id} does not belong to the requested case")
    return matching


def get_request(case_id: str) -> dict[str, Any]:
    """Return the scored or worked-sample request and its case source ID."""
    request = _requests().get(case_id)
    if request is None:
        raise ValueError(f"unknown case_id {case_id}")
    return {"source_id": case_id, "request": request}


def get_brief(campaign_id: str) -> dict[str, Any]:
    """Return the campaign brief whose published campaign ID matches."""
    campaign_id_pattern = re.compile(
        rf"\*\*Campaign ID\*\*\s+`{re.escape(campaign_id)}`"
    )
    for path in sorted((DATASET_DIR / "campaign_briefs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if campaign_id_pattern.search(text):
            return {
                "source_id": f"campaign-brief:{campaign_id}",
                "campaign_id": campaign_id,
                "text": text,
            }
    raise ValueError(f"unknown campaign_id {campaign_id}")


def list_eligible_scopes(case_id: str, as_of: str) -> dict[str, Any]:
    """List eligible case placements with their scope source IDs and spend caps."""
    _validate_as_of(as_of)
    records = [
        {"source_id": scope["scope_id"], **scope}
        for scope in _case_scopes(case_id)
        if scope["eligible"] == 1
    ]
    return {"as_of": as_of, "records": records}


def _deliveries(
    case_id: str,
    as_of: str,
    scope_id: str | None = None,
    ad_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    _validate_as_of(as_of)
    scopes = _scope_filter(_case_scopes(case_id), scope_id)
    scope_map = {scope["scope_id"]: scope for scope in scopes}
    all_deliveries = _read_sqlite("delivery_report.sqlite", "SELECT * FROM delivery_report")
    deliveries = [
        row for row in all_deliveries
        if row["scope_id"] in scope_map
        and row["delivery_date"] <= as_of
        and (ad_id is None or row["ad_id"] == ad_id)
    ]
    deliveries.sort(key=lambda row: (row["delivery_date"], row["delivery_id"]))
    return deliveries, scope_map


def get_performance(
    case_id: str,
    as_of: str,
    *,
    scope_id: str | None = None,
    ad_id: str | None = None,
) -> dict[str, Any]:
    """Return deliveries and outcome reports published by the case cutoff."""
    deliveries, scope_map = _deliveries(case_id, as_of, scope_id, ad_id)
    delivery_ids = {row["delivery_id"] for row in deliveries}
    outcomes = _read_sqlite("outcome_reports.sqlite", "SELECT * FROM outcome_reports")
    outcomes_by_delivery: dict[str, list[dict[str, Any]]] = {}
    for row in outcomes:
        if row["delivery_id"] in delivery_ids and row["reported_on"] and row["reported_on"] <= as_of:
            outcomes_by_delivery.setdefault(row["delivery_id"], []).append(
                {"source_id": row["report_id"], **row}
            )

    records = []
    for delivery in deliveries:
        records.append({
            "source_id": delivery["delivery_id"],
            **delivery,
            "scope": {
                "source_id": delivery["scope_id"],
                "region": scope_map[delivery["scope_id"]]["region"],
                "eligible": scope_map[delivery["scope_id"]]["eligible"],
                "max_spend_usd": scope_map[delivery["scope_id"]]["max_spend_usd"],
            },
            "outcome_reports": outcomes_by_delivery.get(delivery["delivery_id"], []),
        })
    return {"case_id": case_id, "as_of": as_of, "records": records}


def get_secondary_metric(
    case_id: str,
    metric: str,
    as_of: str,
    *,
    scope_id: str | None = None,
    ad_id: str | None = None,
) -> dict[str, Any]:
    """Return matching secondary reports published by the case cutoff."""
    deliveries, _ = _deliveries(case_id, as_of, scope_id, ad_id)
    delivery_map = {row["delivery_id"]: row for row in deliveries}
    reports = _read_sqlite("secondary_reports.sqlite", "SELECT * FROM secondary_reports")
    records = []
    for row in reports:
        delivery = delivery_map.get(row["delivery_id"])
        if (
            delivery is not None
            and row["metric"] == metric
            and row["reported_on"]
            and row["reported_on"] <= as_of
        ):
            records.append({
                "source_id": row["report_id"],
                **row,
                "scope_id": delivery["scope_id"],
                "ad_id": delivery["ad_id"],
            })
    records.sort(key=lambda row: (row["delivery_id"], row["reported_on"], row["source_id"]))
    return {"case_id": case_id, "metric": metric, "as_of": as_of, "records": records}


def get_ad_limits(
    case_id: str,
    as_of: str,
    *,
    scope_id: str | None = None,
    ad_id: str | None = None,
) -> dict[str, Any]:
    """Return every reported limit row visible by as_of, retaining full reasons.

    Future-effective rows are included when their report was visible by the
    cutoff; the reason and effective date let the agent distinguish proposals.
    """
    _validate_as_of(as_of)
    scopes = _scope_filter(_case_scopes(case_id), scope_id)
    scope_ids = {scope["scope_id"] for scope in scopes}
    rows = _read_sqlite("ad_limits.sqlite", "SELECT * FROM ad_limits")
    records = [
        {"source_id": row["limit_id"], **row}
        for row in rows
        if row["scope_id"] in scope_ids
        and row["reported_on"] <= as_of
        and (ad_id is None or row["ad_id"] == ad_id)
    ]
    records.sort(key=lambda row: (row["scope_id"], row["ad_id"], row["effective_on"], row["reported_on"]))
    return {"case_id": case_id, "as_of": as_of, "records": records}


def get_ab_test(
    case_id: str,
    as_of: str,
    *,
    comparison_id: str | None = None,
) -> dict[str, Any]:
    """Return comparison arms for the case that were reported by the cutoff."""
    deliveries, _ = _deliveries(case_id, as_of)
    delivery_ids = {row["delivery_id"] for row in deliveries}
    rows = _read_sqlite("ab_tests.sqlite", "SELECT * FROM ab_tests")
    records = [
        {"source_id": row["comparison_id"], **row}
        for row in rows
        if row["delivery_id"] in delivery_ids
        and row["reported_on"] <= as_of
        and (comparison_id is None or row["comparison_id"] == comparison_id)
    ]
    records.sort(key=lambda row: (row["comparison_id"], row["arm_id"]))
    return {"case_id": case_id, "as_of": as_of, "records": records}


def get_video_segments(
    case_id: str,
    as_of: str,
    *,
    scope_id: str | None = None,
    ad_id: str | None = None,
) -> dict[str, Any]:
    """Return video segment reports published by the case cutoff."""
    deliveries, _ = _deliveries(case_id, as_of, scope_id, ad_id)
    delivery_map = {row["delivery_id"]: row for row in deliveries}
    rows = _read_sqlite("video_segment_metrics.sqlite", "SELECT * FROM video_segment_metrics")
    records = []
    for row in rows:
        delivery = delivery_map.get(row["delivery_id"])
        if delivery is not None and row["reported_on"] <= as_of:
            records.append({
                "source_id": row["segment_report_id"],
                **row,
                "scope_id": delivery["scope_id"],
                "ad_id": delivery["ad_id"],
            })
    records.sort(key=lambda row: (row["delivery_id"], row["segment_start_ms"], row["source_id"]))
    return {"case_id": case_id, "as_of": as_of, "records": records}


from .creative import inspect_creative
from .dossier import build_case_dossier


__all__ = [
    "get_request",
    "get_brief",
    "list_eligible_scopes",
    "get_performance",
    "get_secondary_metric",
    "get_ad_limits",
    "get_ab_test",
    "get_video_segments",
    "inspect_creative",
    "build_case_dossier",
]
