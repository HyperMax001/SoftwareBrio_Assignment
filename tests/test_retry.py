"""Which HTTP outcomes retry, retry once, or give up; backoff bounds; failure mapping."""
import pytest

from src.fetch import (Decision, backoff_delay, classify_status, looks_like_bot_wall, status_for_failure)
from src.models import PageStatus, RetryPolicy

P = RetryPolicy(max_retries=3)


@pytest.mark.parametrize("status", [408, 425, 429, 500, 502, 503, 504, None])
def test_retryable(status):
    assert classify_status(status, P, attempt=1, fresh_retry_used=False) == Decision.RETRY


@pytest.mark.parametrize("status", [400, 401, 404, 410])
def test_never_retry(status):
    assert classify_status(status, P, attempt=1, fresh_retry_used=False) == Decision.GIVE_UP


def test_403_retries_exactly_once_with_fresh_context():
    assert classify_status(403, P, 1, fresh_retry_used=False) == Decision.RETRY_FRESH
    assert classify_status(403, P, 2, fresh_retry_used=True) == Decision.GIVE_UP


def test_success_and_retry_budget():
    assert classify_status(200, P, 1, False) == Decision.DONE
    assert classify_status(503, P, attempt=4, fresh_retry_used=False) == Decision.GIVE_UP  # 1 + 3 retries


def test_backoff_bounds_and_retry_after():
    for attempt in range(1, 10):
        d = backoff_delay(attempt, P)
        assert 0 < d <= P.backoff_cap_s
    assert backoff_delay(1, P, retry_after="7") == 7.0
    assert backoff_delay(1, P, retry_after="999") == P.backoff_cap_s          # capped
    assert backoff_delay(1, P, retry_after="Wed, 21 Oct 2026 07:28:00 GMT") <= P.backoff_cap_s


def test_failure_mapping():
    assert status_for_failure(403, False, False) == PageStatus.BLOCKED
    assert status_for_failure(200, False, True) == PageStatus.BLOCKED
    assert status_for_failure(404, False, False) == PageStatus.NOT_FOUND
    assert status_for_failure(None, True, False) == PageStatus.TIMEOUT
    assert status_for_failure(None, False, False) == PageStatus.ERROR


def test_bot_wall_detection_only_on_short_pages():
    assert looks_like_bot_wall("Just a moment...", "Checking your browser before accessing")
    assert not looks_like_bot_wall("Security", "We protect logins with captcha. " * 200)
