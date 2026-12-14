import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import (
    get_ab_test,
    get_ad_limits,
    get_brief,
    get_performance,
    get_request,
    get_secondary_metric,
    get_video_segments,
    inspect_creative,
    list_eligible_scopes,
)
import tools.creative as creative_module


CASE_ID = "case_01"
AS_OF = "2026-06-05"


def test_get_request_returns_case_01_request_and_source_id():
    result = get_request(CASE_ID)
    assert result["source_id"] == CASE_ID
    assert result["request"]["campaign_id"] == "campaign_03"
    assert result["request"]["as_of"] == AS_OF
    assert result["request"]["budget_usd"] == "180.0"
    json.dumps(result)


def test_get_brief_returns_starbucks_brief_and_source_id():
    result = get_brief("campaign_03")
    assert result["source_id"] == "campaign-brief:campaign_03"
    assert "Starbucks" in result["text"]
    assert "first fulfilled in-app order" in result["text"]
    json.dumps(result)


def test_list_eligible_scopes_returns_case_01_scopes():
    result = list_eligible_scopes(CASE_ID, AS_OF)
    assert [row["source_id"] for row in result["records"]] == ["scope_110", "scope_29"]
    assert {row["region"] for row in result["records"]} == {"Boston", "Seattle"}
    assert {row["max_spend_usd"] for row in result["records"]} == {70.0, 110.0}
    json.dumps(result)


def test_get_performance_returns_as_of_outcomes_for_case_01():
    result = get_performance(CASE_ID, AS_OF)
    records = {row["source_id"]: row for row in result["records"]}
    assert set(records) == {"delivery_01", "delivery_02", "delivery_03", "delivery_04"}
    counts = {
        delivery_id: [r["count"] for r in row["outcome_reports"] if r["stage"] == "outcome"]
        for delivery_id, row in records.items()
    }
    assert counts == {"delivery_01": [12], "delivery_02": [8], "delivery_03": [15], "delivery_04": [9]}
    json.dumps(result)


def test_get_secondary_metric_keeps_pending_cutoff_row_and_hides_later_row():
    result = get_secondary_metric(CASE_ID, "seven_day_uninstall_rate", AS_OF)
    records = {row["source_id"]: row for row in result["records"]}
    assert set(records) == {
        "secondary-report_01", "secondary-report_02", "secondary-report_03", "secondary-report_04"
    }
    assert records["secondary-report_04"]["numerator"] is None
    assert records["secondary-report_04"]["settles_on"] == "2026-06-08"
    assert "secondary-report_05" not in records
    json.dumps(result)


def test_get_ad_limits_returns_all_visible_case_01_rows_with_full_reason():
    result = get_ad_limits(CASE_ID, AS_OF)
    assert [row["source_id"] for row in result["records"]] == ["ad-limit_01"]
    row = result["records"][0]
    assert row["max_spend_usd"] == 55.0
    assert row["remaining_capacity"] == 12
    assert row["reason"] == "Boston operations cleared up to $55 of additional spend for this placement and variant."
    json.dumps(result)


def test_get_ab_test_returns_boston_arms_reported_by_cutoff():
    result = get_ab_test(CASE_ID, AS_OF)
    assert [(row["comparison_id"], row["arm_id"], row["delivery_id"]) for row in result["records"]] == [
        ("ab-test_01", "arm_01", "delivery_01"),
        ("ab-test_01", "arm_02", "delivery_02"),
    ]
    assert all("video" in row["changed_element"] and "text only" in row["changed_element"] for row in result["records"])
    json.dumps(result)


def test_get_video_segments_returns_case_01_cutoff_segments():
    result = get_video_segments(CASE_ID, AS_OF)
    records = {row["source_id"]: row for row in result["records"]}
    assert set(records) == {
        "video-segment_01", "video-segment_02", "video-segment_471", "video-segment_472"
    }
    assert records["video-segment_02"]["segment_start_ms"] == 3000
    assert records["video-segment_02"]["segment_end_ms"] == 4000
    json.dumps(result)


def test_inspect_creative_video_uses_ffmpeg_timestamp_and_caches_result(tmp_path, monkeypatch):
    extracted = []
    api_calls = []

    def extract_frame(path, seconds):
        extracted.append((path.name, seconds))
        return b"mocked-frame-bytes"

    def call_gemini(image_bytes, mime_type):
        api_calls.append((image_bytes, mime_type))
        return {
            "creative_summary": "A phone beside a pickup-time selector.",
            "visible_text": ["Order ahead in the app"],
            "visual_details": ["Phone close-up"],
            "placement_notes": [],
        }

    monkeypatch.setattr(creative_module, "_extract_video_frame", extract_frame)
    monkeypatch.setattr(creative_module, "_call_gemini", call_gemini)

    first = inspect_creative("ad_13", ["00:03"], cache_dir=tmp_path)
    second = inspect_creative("ad_13", [3.0], cache_dir=tmp_path)

    assert first["results"][0]["timestamp"] == "00:00:03.000"
    assert first["results"][0]["cache_hit"] is False
    assert second["results"][0]["cache_hit"] is True
    assert extracted == [("scheduled-pickup-1094349916323568.mp4", 3.0)]
    assert api_calls == [(b"mocked-frame-bytes", "image/jpeg")]
    assert list(tmp_path.glob("*.json"))


def test_video_timestamps_accept_milliseconds_seconds_and_mm_ss():
    parse = creative_module._normalize_timestamp

    assert parse("0ms") == ("00:00:00.000", 0.0)
    assert parse("3000 ms") == ("00:00:03.000", 3.0)
    assert parse("3 seconds") == ("00:00:03.000", 3.0)
    assert parse("00:03") == ("00:00:03.000", 3.0)


def test_inspect_creative_returns_ad_copy_after_vision_failure(tmp_path, monkeypatch):
    from gemini_runtime import GeminiAPIError

    monkeypatch.setattr(creative_module, "_extract_video_frame", lambda path, seconds: b"frame")

    def fail_vision(image_bytes, mime_type):
        raise GeminiAPIError(503, '{"error":"busy"}')

    monkeypatch.setattr(creative_module, "_call_gemini", fail_vision)
    result = inspect_creative("ad_13", ["00:03"], cache_dir=tmp_path)

    assert result["media_status"] == "vision_unavailable"
    assert result["ad_copy"]
    assert result["api_error"]["status"] == 503
    assert result["source_id"] == "ad_13"


def test_inspect_creative_image_uses_vision_and_caches_result(tmp_path, monkeypatch):
    api_calls = []

    def call_gemini(image_bytes, mime_type):
        api_calls.append((len(image_bytes), mime_type))
        return {
            "creative_summary": "An IKEA safety creative.",
            "visible_text": ["Safer homes start here"],
            "visual_details": ["Dresser and wall anchor"],
            "placement_notes": [],
        }

    monkeypatch.setattr(creative_module, "_call_gemini", call_gemini)
    first = inspect_creative("ad_01", cache_dir=tmp_path)
    second = inspect_creative("ad_01", cache_dir=tmp_path)

    assert first["media_status"] == "inspected"
    assert first["results"][0]["timestamp"] is None
    assert first["results"][0]["cache_hit"] is False
    assert second["results"][0]["cache_hit"] is True
    assert len(api_calls) == 1
    assert api_calls[0][1] == "image/jpeg"


def test_creative_parser_accepts_fenced_json():
    expected = {
        "creative_summary": "A phone with a pickup selector.",
        "visible_text": ["Order ahead"],
        "visual_details": ["Phone close-up"],
        "placement_notes": [],
    }
    response = "```json\n" + json.dumps(expected) + "\n```"

    assert creative_module._parse_analysis_response(response) == expected
