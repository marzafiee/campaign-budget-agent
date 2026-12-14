import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemini_runtime import (
    gemini_retry_delay,
    get_gemini_request_count,
    record_gemini_request,
    reset_gemini_request_state,
    unrecord_gemini_request,
)


def test_503_backoff_is_longer_than_429_and_busy_attempts_are_not_counted():
    reset_gemini_request_state()
    record_gemini_request()
    assert get_gemini_request_count() == 1

    unrecord_gemini_request()
    assert get_gemini_request_count() == 0
    assert gemini_retry_delay(None, 1, 503) >= 30
    assert gemini_retry_delay(None, 1, 429) < 30

    reset_gemini_request_state()
