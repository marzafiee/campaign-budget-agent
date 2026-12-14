"""Small process-local pacing guard shared by Gemini requests."""

from __future__ import annotations

import threading
import time
import re
import random


MIN_REQUEST_INTERVAL_SECONDS = 15.0
_LOCK = threading.Lock()
_LAST_REQUEST_STARTED = 0.0
_STATE_LOCK = threading.Lock()
_REQUEST_COUNT = 0
_DAILY_QUOTA_EXHAUSTED = False
_RUN_DEADLINE: float | None = None


class GeminiAPIError(RuntimeError):
    """Sanitized API error metadata for traces and tool responses."""

    def __init__(self, status: int | str, body: str):
        self.status = status
        self.body = body
        super().__init__(f"GeminiAPIError({status})")


class DailyQuotaExceededError(RuntimeError):
    """Raised after the API confirms that the model's daily quota is exhausted."""

    def __init__(self):
        super().__init__("GeminiDailyQuotaExceededError")


class RunDeadlineExceededError(RuntimeError):
    """Raised before a model call when the scored-run wall clock has expired."""

    def __init__(self):
        super().__init__("GeminiRunDeadlineExceededError")


def set_run_deadline(deadline: float | None) -> None:
    global _RUN_DEADLINE
    with _STATE_LOCK:
        _RUN_DEADLINE = deadline


def request_time_remaining() -> float:
    with _STATE_LOCK:
        deadline = _RUN_DEADLINE
    if deadline is None:
        return float("inf")
    return deadline - time.monotonic()


def ensure_before_run_deadline() -> float:
    remaining = request_time_remaining()
    if remaining <= 0:
        raise RunDeadlineExceededError()
    return remaining


def sleep_with_run_deadline(seconds: float) -> None:
    remaining = ensure_before_run_deadline()
    if seconds >= remaining:
        time.sleep(max(0.0, remaining))
        raise RunDeadlineExceededError()
    time.sleep(seconds)


def record_gemini_request() -> int:
    """Count one outbound request that consumes the model request quota."""
    global _REQUEST_COUNT
    with _STATE_LOCK:
        _REQUEST_COUNT += 1
        return _REQUEST_COUNT


def unrecord_gemini_request() -> int:
    """Exclude a Google 503 busy response from quota usage accounting."""
    global _REQUEST_COUNT
    with _STATE_LOCK:
        _REQUEST_COUNT = max(0, _REQUEST_COUNT - 1)
        return _REQUEST_COUNT


def gemini_retry_delay(headers: object, attempt: int, status: int | None = None) -> float:
    """Use a longer recovery pause for service-busy 503s, leaving 429 pacing intact."""
    retry_after = None
    if headers is not None:
        try:
            retry_after = float(headers.get("Retry-After", ""))  # type: ignore[attr-defined]
        except (TypeError, ValueError, AttributeError):
            retry_after = None
    base = min(30 * (2 ** (attempt - 1)), 180) if status == 503 else min(2 ** (attempt - 1), 12)
    return max(float(base), retry_after or 0.0) + random.uniform(0, 0.25)


def get_gemini_request_count() -> int:
    with _STATE_LOCK:
        return _REQUEST_COUNT


def reset_gemini_request_state() -> None:
    """Reset process-level run accounting before a new submission run."""
    global _REQUEST_COUNT, _DAILY_QUOTA_EXHAUSTED, _RUN_DEADLINE
    with _STATE_LOCK:
        _REQUEST_COUNT = 0
        _DAILY_QUOTA_EXHAUSTED = False
        _RUN_DEADLINE = None


def mark_daily_quota_exhausted() -> None:
    global _DAILY_QUOTA_EXHAUSTED
    with _STATE_LOCK:
        _DAILY_QUOTA_EXHAUSTED = True


def is_daily_quota_exhausted() -> bool:
    with _STATE_LOCK:
        return _DAILY_QUOTA_EXHAUSTED


def error_is_daily_quota(status: int | str, body: str) -> bool:
    """Recognize daily request or token quota errors without broad 429 guesses."""
    if str(status) != "429":
        return False
    lowered = body.lower()
    return any(marker in lowered for marker in (
        "generaterequestsperdayperprojectpermodel",
        "generate_content_free_tier_requests",
        "per day limit exceeded",
        "per-day limit exceeded",
        "daily quota exceeded",
        "requests per day limit exceeded",
        "tokens per day limit exceeded",
    ))


def redact_error_body(body: bytes | str, api_key: str | None = None) -> str:
    """Preserve the complete error body while removing credential-shaped text."""
    if isinstance(body, bytes):
        text = body.decode("utf-8", errors="replace")
    else:
        text = str(body)
    if api_key:
        text = text.replace(api_key, "[REDACTED_API_KEY]")
    text = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", text)
    text = re.sub(
        r"(?i)(x-goog-api-key\s*[\"']?\s*[:=]\s*[\"']?)[^\s,\"'}]+",
        r"\1[REDACTED_API_KEY]",
        text,
    )
    return text


def pace_gemini_request() -> None:
    """Keep starts at least fifteen seconds apart (four requests per minute)."""
    global _LAST_REQUEST_STARTED
    with _LOCK:
        now = time.monotonic()
        wait = MIN_REQUEST_INTERVAL_SECONDS - (now - _LAST_REQUEST_STARTED)
        remaining = request_time_remaining()
        if remaining <= 0:
            raise RunDeadlineExceededError()
        if wait > remaining:
            time.sleep(max(0.0, remaining))
            raise RunDeadlineExceededError()
        if wait > 0:
            time.sleep(wait)
        ensure_before_run_deadline()
        _LAST_REQUEST_STARTED = time.monotonic()


__all__ = [
    "DailyQuotaExceededError",
    "GeminiAPIError",
    "RunDeadlineExceededError",
    "MIN_REQUEST_INTERVAL_SECONDS",
    "error_is_daily_quota",
    "ensure_before_run_deadline",
    "gemini_retry_delay",
    "get_gemini_request_count",
    "is_daily_quota_exhausted",
    "mark_daily_quota_exhausted",
    "pace_gemini_request",
    "record_gemini_request",
    "redact_error_body",
    "request_time_remaining",
    "set_run_deadline",
    "sleep_with_run_deadline",
    "unrecord_gemini_request",
    "reset_gemini_request_state",
]
