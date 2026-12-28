"""Retry Hub calls through rate limits (429) and server errors (5xx).

The Hub rate-limits commits when many jobs finish at once. A final upload that gave up after a few minutes of
429s lost a whole run's results (2026-12-24), so the final uploads retry for up to ~75 minutes: Retry-After is
honored when the Hub sends it, otherwise exponential backoff with jitter, each wait capped at 5 minutes.
Client errors such as 401/403/404 are not retried.
"""

from __future__ import annotations

import email.utils
import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
MAX_WAIT = 300.0       # seconds, cap on one wait
BUDGET = 75 * 60.0     # seconds, total time spent retrying before giving up
BASE = 5.0             # seconds, first backoff step


def _status(exc: BaseException) -> int | None:
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", None)
    return code if isinstance(code, int) else None


def _transport_error(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    # httpx / requests network errors, without importing either.
    return any(c.__name__ in {"TransportError", "ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout",
                              "RemoteProtocolError", "ChunkedEncodingError"}
               for c in type(exc).__mro__)


def is_retryable(exc: BaseException) -> bool:
    status = _status(exc)
    if status is not None:
        return status in RETRYABLE_STATUS
    return _transport_error(exc)


def retry_after(exc: BaseException) -> float | None:
    """Seconds the server asked us to wait (Retry-After: seconds or an HTTP date), if any."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        value = headers.get("Retry-After") or headers.get("retry-after")
    except AttributeError:
        return None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - time.time()) if when else None


def call_with_retry(fn: Callable[[], T], *, what: str = "Hub call", budget: float = BUDGET,
                    max_wait: float = MAX_WAIT, base: float = BASE,
                    sleep: Callable[[float], None] | None = None,
                    clock: Callable[[], float] = time.monotonic) -> T:
    """fn() retried on 429/5xx/network errors until `budget` seconds have been spent; other errors raise at once."""
    sleep = sleep or time.sleep  # looked up per call, so tests can patch time.sleep
    start = clock()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_retryable(exc):
                raise
            left = budget - (clock() - start)
            hinted = retry_after(exc)
            if hinted is None:
                step = min(max_wait, base * 2 ** attempt)
                wait = step / 2 + random.uniform(0, step / 2)  # exponential backoff, equal jitter
            else:
                wait = hinted
            wait = min(max(wait, 1.0), max_wait)
            if wait > left:
                print(f"{what} failed after {attempt + 1} tries ({_status(exc) or type(exc).__name__}); "
                      f"retry budget spent", flush=True)
                raise
            attempt += 1
            detail = (str(exc).splitlines() or [""])[0][:200]
            print(f"{what} failed ({_status(exc) or type(exc).__name__}: {detail}); retry {attempt} in {wait:.0f}s",
                  flush=True)
            sleep(wait)
