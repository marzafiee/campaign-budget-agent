import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from agent import _apply_engine_owned_fields, deterministic_fallback_plan, validate_submitted_plan
from tools import build_case_dossier, get_video_segments


ROOT = CODE_DIR.parent


def test_dossier_compacts_case_01_and_case_11_metrics():
    case_01 = build_case_dossier("case_01")
    rows_01 = {
        (row["ad_variant_id"], row["scope"]["scope_id"]): row
        for row in case_01["ad_scope_evidence"]
    }
    assert rows_01[("ad_13", "scope_110")]["cost_per_outcome_usd"] == 6.0
    assert rows_01[("ad_13", "scope_110")]["secondary"]["meets_limit"] is False
    assert rows_01[("ad_12", "scope_29")]["secondary"]["status"] == "pending"
    assert rows_01[("ad_12", "scope_110")]["visible_limits"][0]["reason"].startswith("Boston operations cleared")

    case_11 = build_case_dossier("case_11")
    rows_11 = {
        (row["ad_variant_id"], row["scope"]["scope_id"]): row
        for row in case_11["ad_scope_evidence"]
    }
    assert rows_11[("ad_47", "scope_17")]["secondary"]["operator"] == ">="
    assert rows_11[("ad_47", "scope_17")]["secondary"]["meets_limit"] is True
    assert rows_11[("ad_48", "scope_17")]["secondary"]["meets_limit"] is False


def test_deterministic_fallback_matches_sample_allocations_for_requested_cases():
    expected = {
        "case_01": {("ad_12", "scope_110", 55.0), ("ad_13", "scope_29", 110.0)},
        "case_11": {("ad_47", "scope_17", 78.0), ("ad_48", "scope_96", 66.0)},
    }

    for case_id in ("case_01", "case_11"):
        dossier = build_case_dossier(case_id)
        plan, filters = deterministic_fallback_plan(dossier)
        assert validate_submitted_plan(plan, dossier, require_request_outputs=False) == []
        actual = {
            (row["ad_variant_id"], row["scope"]["scope_id"], float(row["allocation_usd"]))
            for row in plan["allocations_json"]
        }
        assert actual == expected[case_id]
        assert filters["positive_cap"] == 2


def test_submit_gate_rejects_wrong_secondary_operator_and_overbudget_plan():
    dossier = build_case_dossier("case_11")
    plan, _ = deterministic_fallback_plan(dossier)
    plan["decision_metrics_json"][0]["secondary"]["operator"] = "<="
    operator_errors = validate_submitted_plan(plan, dossier)
    assert any("operator" in error for error in operator_errors)

    overbudget, _ = deterministic_fallback_plan(dossier)
    overbudget["unallocated_budget_usd"] = 500
    budget_errors = validate_submitted_plan(overbudget, dossier)
    assert any("budget" in error for error in budget_errors)


def test_submit_gate_rejects_partial_cap_with_unallocated_budget_without_reason():
    dossier = build_case_dossier("case_01")
    plan, _ = deterministic_fallback_plan(dossier)
    allocation = next(
        row for row in plan["allocations_json"]
        if row["ad_variant_id"] == "ad_13" and row["scope"]["scope_id"] == "scope_29"
    )
    allocation["allocation_usd"] = 90
    plan["unallocated_budget_usd"] += 20
    plan["rationale"] = "Allocate the rest where performance is strongest."

    errors = validate_submitted_plan(plan, dossier, require_request_outputs=False)
    assert any("below its tightest cap" in error for error in errors)

    evidence_id = "scope_29"
    plan["evidence_refs_json"].append({
        "source_id": evidence_id,
        "detail": "Seattle scope capacity relevant to the partial allocation.",
    })
    plan["rationale"] = (
        f"For ad_13 in scope_29, retain this headroom because {evidence_id} "
        "supports reserving budget for the requested follow-up test."
    )
    assert validate_submitted_plan(plan, dossier, require_request_outputs=False) == []


def test_submit_gate_requires_requested_proposal_and_complete_test_fields():
    dossier = build_case_dossier("case_01")
    plan, _ = deterministic_fallback_plan(dossier)
    missing = validate_submitted_plan(plan, dossier)
    assert any("proposed test" in error for error in missing)

    plan["comparisons_json"] = [{
        "status": "proposed",
        "comparison_id": None,
        "arms": ["current opening"],
        "varied": [],
        "held_fixed": [],
        "decision_rule": None,
    }]
    incomplete = validate_submitted_plan(plan, dossier)
    assert any("at least two named arms" in error for error in incomplete)

    plan["comparisons_json"] = [{
        "status": "proposed",
        "comparison_id": None,
        "arms": ["current opening", "order-ahead opening"],
        "varied": ["opening shot"],
        "held_fixed": ["audience", "offer", "CTA", "placement"],
        "decision_rule": "Use the new opening if confirmed orders improve without exceeding the uninstall limit.",
    }]
    plan["creative_recommendations_json"] = [{
        "ad_variant_id": "ad_13",
        "element": "video opening",
        "proposed_change": "Open on the phone ordering shot.",
        "reference": "00:03–00:04",
        "reason": "The frame supports the proposed opening test.",
        "source_id": "video-segment_02",
    }]
    plan["evidence_refs_json"].append({
        "source_id": "video-segment_02",
        "detail": "The cited segment has the largest adjacent CTA-click increase.",
    })
    video_segments = get_video_segments("case_01", dossier["as_of"])["records"]
    assert validate_submitted_plan(
        plan,
        dossier,
        {"video-segment_02", "ad_13@00:00:03.000"},
        video_segments_checked=True,
        video_segments_unfiltered_checked=True,
        video_segment_records=video_segments,
    ) == []


def test_engine_plan_owns_allocation_and_metric_fields():
    model_plan = {
        "allocations_json": [],
        "unallocated_budget_usd": 999,
        "decision_metrics_json": [],
        "creative_recommendations_json": [{"source_id": "video-segment_02"}],
        "comparisons_json": [{"comparison_id": "opening-shot-test"}],
        "evidence_refs_json": [{"source_id": "video-segment_02"}],
        "rationale": "The engine allocation is explained here.",
    }
    engine_plan = {
        "allocations_json": [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110}],
        "unallocated_budget_usd": 70,
        "decision_metrics_json": [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}}],
    }

    result = _apply_engine_owned_fields(model_plan, engine_plan)

    for field in ("allocations_json", "unallocated_budget_usd", "decision_metrics_json"):
        assert result[field] == engine_plan[field]
    for field in ("creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"):
        assert result[field] == model_plan[field]
