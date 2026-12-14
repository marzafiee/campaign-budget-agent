"""Build a compact, cutoff-safe evidence dossier for one case."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from ad_limit_gate import AmbiguousLimitError, UnclearLimitError, limit_status, resolve_current_limit

from . import (
    get_ab_test,
    get_ad_limits,
    get_brief,
    get_performance,
    get_request,
    get_secondary_metric,
    list_eligible_scopes,
)


def _numeric(value: Any) -> float | None:
    try:
        if value is None or isinstance(value, bool):
            return None
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _round(value: float | None, places: int = 4) -> float | None:
    return round(value, places) if value is not None else None


def _meets_limit(value: float | None, operator: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == "<":
        return value < limit
    if operator == ">=":
        return value >= limit
    if operator == ">":
        return value > limit
    if operator in ("=", "=="):
        return value == limit
    return None


def build_case_dossier(case_id: str) -> dict[str, Any]:
    """Run cutoff-aware fact tools once and compact their evidence by ad/scope.

    Video segment and creative inspection tools are intentionally left for the
    model to call only when the request needs visual or timestamp evidence.
    """
    request_result = get_request(case_id)
    request = request_result["request"]
    as_of = request["as_of"]
    campaign_id = request["campaign_id"]
    brief_result = get_brief(campaign_id)
    scope_result = list_eligible_scopes(case_id, as_of)
    eligible_scopes = scope_result["records"]
    eligible_by_id = {str(row["scope_id"]): row for row in eligible_scopes}
    performance_result = get_performance(case_id, as_of)
    secondary_result = get_secondary_metric(case_id, request["secondary_metric"], as_of)
    limit_result = get_ad_limits(case_id, as_of)
    ab_result = get_ab_test(case_id, as_of)

    deliveries_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    pair_order: list[tuple[str, str]] = []
    for delivery in performance_result["records"]:
        scope_id = str(delivery.get("scope_id", ""))
        if scope_id not in eligible_by_id:
            continue
        pair = (str(delivery.get("ad_id", "")), scope_id)
        if pair not in deliveries_by_pair:
            pair_order.append(pair)
        deliveries_by_pair[pair].append(delivery)

    limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in limit_result["records"]:
        pair = (str(row.get("ad_id", "")), str(row.get("scope_id", "")))
        if pair[1] in eligible_by_id:
            limits_by_pair[pair].append(row)
            if pair not in deliveries_by_pair:
                pair_order.append(pair)
                deliveries_by_pair[pair] = []

    secondary_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in secondary_result["records"]:
        secondary_by_delivery[str(row.get("delivery_id", ""))].append(row)

    ab_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ab_result["records"]:
        ab_by_delivery[str(row.get("delivery_id", ""))].append(row)

    success_event = str(request.get("success_event") or "")
    operator = str(request.get("secondary_operator") or "")
    secondary_limit = _numeric(request.get("secondary_limit_pct"))
    metrics: list[dict[str, Any]] = []
    for ad_id, scope_id in pair_order:
        deliveries = deliveries_by_pair[(ad_id, scope_id)]
        scope = eligible_by_id[scope_id]
        spend = sum(_numeric(row.get("spend_usd")) or 0.0 for row in deliveries)
        outcome_rows: list[dict[str, Any]] = []
        secondary_rows: list[dict[str, Any]] = []
        ab_rows: list[dict[str, Any]] = []
        for delivery in deliveries:
            for outcome in delivery.get("outcome_reports", []):
                if outcome.get("stage") == "outcome" and outcome.get("event") == success_event:
                    outcome_rows.append(outcome)
            delivery_id = str(delivery.get("delivery_id", ""))
            secondary_rows.extend(secondary_by_delivery.get(delivery_id, []))
            ab_rows.extend(ab_by_delivery.get(delivery_id, []))

        qualifying = sum(int(_numeric(row.get("count")) or 0) for row in outcome_rows)
        cost = spend / qualifying if qualifying > 0 else None
        expected_delivery_ids = {str(row.get("delivery_id", "")) for row in deliveries}
        reports_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in secondary_rows:
            reports_by_delivery[str(row.get("delivery_id", ""))].append(row)

        completed_secondary: list[dict[str, Any]] = []
        pending_delivery_ids: set[str] = set()
        for delivery_id in expected_delivery_ids:
            matched = reports_by_delivery.get(delivery_id, [])
            usable = [
                row for row in matched
                if _numeric(row.get("numerator")) is not None
                and _numeric(row.get("denominator")) is not None
                and (_numeric(row.get("denominator")) or 0) > 0
            ]
            if usable:
                completed_secondary.append(usable[-1])
            elif matched:
                pending_delivery_ids.add(delivery_id)

        numerator = sum(_numeric(row.get("numerator")) or 0.0 for row in completed_secondary)
        denominator = sum(_numeric(row.get("denominator")) or 0.0 for row in completed_secondary)
        secondary_value = numerator / denominator * 100 if denominator > 0 else None
        if expected_delivery_ids and len(completed_secondary) == len(expected_delivery_ids):
            secondary_status = "confirmed"
        elif completed_secondary:
            secondary_status = "partial_window"
        elif pending_delivery_ids:
            secondary_status = "pending"
        else:
            secondary_status = "unavailable"

        visible_limits: list[dict[str, Any]] = []
        raw_limit_rows = limits_by_pair.get((ad_id, scope_id), [])
        for row in raw_limit_rows:
            visible_limits.append({**row, "classification": limit_status(row, as_of)})
        current_limit_id: str | None = None
        current_limit_status = "none"
        try:
            current_limit = resolve_current_limit(raw_limit_rows, scope_id, ad_id, as_of)
            if current_limit is not None:
                current_limit_id = str(current_limit.get("limit_id"))
                current_limit_status = "current"
        except UnclearLimitError:
            current_limit_status = "unclear"
        except AmbiguousLimitError:
            current_limit_status = "ambiguous"

        ids: set[str] = {scope_id}
        ids.update(str(row["source_id"]) for row in deliveries if row.get("source_id"))
        ids.update(str(row["source_id"]) for row in outcome_rows if row.get("source_id"))
        ids.update(str(row["source_id"]) for row in secondary_rows if row.get("source_id"))
        ids.update(str(row["source_id"]) for row in ab_rows if row.get("source_id"))
        ids.update(str(row["source_id"]) for row in visible_limits if row.get("source_id"))
        metrics.append({
            "ad_variant_id": ad_id,
            "scope": {
                "scope_id": scope_id,
                "region": scope.get("region"),
                "max_spend_usd": _numeric(scope.get("max_spend_usd")),
            },
            "spend_usd": _round(spend, 2),
            "qualifying_outcomes": qualifying,
            "cost_per_outcome_usd": _round(cost, 4),
            "primary_status": "confirmed" if qualifying > 0 else "unavailable",
            "secondary": {
                "name": request["secondary_metric"],
                "value_pct": _round(secondary_value, 4),
                "numerator": _round(numerator, 4) if denominator else None,
                "denominator": _round(denominator, 4) if denominator else None,
                "status": secondary_status,
                "operator": operator,
                "limit_pct": secondary_limit,
                "meets_limit": _meets_limit(secondary_value, operator, secondary_limit)
                if secondary_status == "confirmed" else None,
            },
            "delivery_ids": sorted(expected_delivery_ids),
            "outcome_source_ids": sorted({str(row["source_id"]) for row in outcome_rows if row.get("source_id")}),
            "secondary_source_ids": sorted({str(row["source_id"]) for row in secondary_rows if row.get("source_id")}),
            "ab_tests": [
                {
                    "source_id": row.get("source_id"),
                    "comparison_id": row.get("comparison_id"),
                    "arm_id": row.get("arm_id"),
                    "delivery_id": row.get("delivery_id"),
                    "changed_element": row.get("changed_element"),
                    "held_fixed": row.get("held_fixed"),
                    "assignment_method": row.get("assignment_method"),
                    "reported_on": row.get("reported_on"),
                }
                for row in ab_rows
            ],
            "visible_limits": visible_limits,
            "current_limit_id": current_limit_id,
            "current_limit_status": current_limit_status,
            "source_ids": sorted(ids),
        })

    source_ids = {str(request_result["source_id"]), str(brief_result["source_id"])}
    source_ids.update(str(row["source_id"]) for row in eligible_scopes if row.get("source_id"))
    for metric in metrics:
        source_ids.update(metric["source_ids"])

    compact_request = {
        key: request.get(key)
        for key in (
            "case_id", "campaign_id", "question", "as_of", "decision_deadline",
            "budget_usd", "objective", "success_event", "outcome_value_usd",
            "secondary_metric", "secondary_operator", "secondary_limit_pct",
        )
    }
    return {
        "case_id": case_id,
        "source_id": request_result["source_id"],
        "as_of": as_of,
        "request": compact_request,
        "campaign_brief": {"source_id": brief_result["source_id"], "text": brief_result["text"]},
        "eligible_scopes": [
            {
                "source_id": row["source_id"],
                "scope_id": row["scope_id"],
                "region": row.get("region"),
                "max_spend_usd": _numeric(row.get("max_spend_usd")),
            }
            for row in eligible_scopes
        ],
        "ad_scope_evidence": metrics,
        "ab_tests": [
            {
                "source_id": row.get("source_id"),
                "comparison_id": row.get("comparison_id"),
                "arm_id": row.get("arm_id"),
                "delivery_id": row.get("delivery_id"),
                "changed_element": row.get("changed_element"),
                "held_fixed": row.get("held_fixed"),
                "assignment_method": row.get("assignment_method"),
                "reported_on": row.get("reported_on"),
            }
            for row in ab_result["records"]
        ],
        "source_ids": sorted(source_ids),
    }


__all__ = ["build_case_dossier"]
