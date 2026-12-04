"""Centralized internet and Gemini service connectivity detection with TTL caching."""

from __future__ import annotations

import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


_GEMINI_HEALTH_URL = "https://generativelanguage.googleapis.com/"
_TCP_PROBE_TARGETS: tuple[tuple[str, int], ...] = (
    ("1.1.1.1", 443),
    ("8.8.8.8", 443),
)
_TCP_TIMEOUT_SECONDS = 1.2
_HTTPS_TIMEOUT_SECONDS = 1.8
_ONLINE_CACHE_TTL_SECONDS = 15.0
_DEGRADED_CACHE_TTL_SECONDS = 4.0

OFFLINE_TITLE = "No Internet Connection"
OFFLINE_ACTION_MESSAGE = "Connect to the internet to use this feature."
GEMINI_UNAVAILABLE_TITLE = "Gemini Unavailable"
GEMINI_UNAVAILABLE_MESSAGE = "Unable to reach the Gemini service. Please try again later."

_CACHE_LOCK = threading.Lock()
_CACHED_STATUS: ConnectivityStatus | None = None

_NETWORK_ERROR_PATTERNS = (
    "getaddrinfo failed",
    "errno 11001",
    "name or service not known",
    "nodename nor servname",
    "temporary failure in name resolution",
    "failed to establish a new connection",
    "network is unreachable",
    "connection refused",
    "connection aborted",
    "connection reset",
    "connecterror",
    "timed out",
)

_GEMINI_UNAVAILABLE_PATTERNS = (
    "500 internal",
    "502 bad gateway",
    "503",
    "504",
    "service unavailable",
    "unavailable",
)

_SECRET_REDACT_RE = re.compile(r"(AIza[0-9A-Za-z\-_]{10,}|key=[^&\s]+)")


@dataclass(frozen=True)
class ConnectivityStatus:
    """Snapshot describing internet and Gemini API service reachability."""

    internet_available: bool
    gemini_available: bool
    state: str  # "online" | "offline" | "gemini_unavailable"
    label: str
    message: str | None
    checked_at: float

    @property
    def can_use_gemini(self) -> bool:
        return self.internet_available and self.gemini_available

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["can_use_gemini"] = self.can_use_gemini
        return payload


def _make_status(
    *,
    internet_available: bool,
    gemini_available: bool,
    now: float | None = None,
) -> ConnectivityStatus:
    ts = time.monotonic() if now is None else now
    if internet_available and gemini_available:
        return ConnectivityStatus(
            internet_available=True,
            gemini_available=True,
            state="online",
            label="Online",
            message=None,
            checked_at=ts,
        )
    if internet_available and not gemini_available:
        return ConnectivityStatus(
            internet_available=True,
            gemini_available=False,
            state="gemini_unavailable",
            label=GEMINI_UNAVAILABLE_TITLE,
            message=GEMINI_UNAVAILABLE_MESSAGE,
            checked_at=ts,
        )
    return ConnectivityStatus(
        internet_available=False,
        gemini_available=False,
        state="offline",
        label=OFFLINE_TITLE,
        message=OFFLINE_ACTION_MESSAGE,
        checked_at=ts,
    )


def _probe_tcp_internet(timeout: float = _TCP_TIMEOUT_SECONDS) -> bool:
    """Return True if at least one public DNS/TCP endpoint accepts a quick connection."""
    for host, port in _TCP_PROBE_TARGETS:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _probe_gemini_endpoint(timeout: float = _HTTPS_TIMEOUT_SECONDS) -> bool:
    """Return True if the Gemini API endpoint responds without transport/5xx failure."""
    req = urllib.request.Request(_GEMINI_HEALTH_URL, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)) < 500
    except urllib.error.HTTPError as err:
        # 4xx (e.g. 401/403/404 without auth headers) confirms Gemini API gateway is reachable.
        return int(getattr(err, "code", 500)) < 500
    except (urllib.error.URLError, TimeoutError, ssl.SSLError, OSError):
        return False


def probe_connectivity() -> ConnectivityStatus:
    """Perform a short-timeout network check distinguishing offline vs Gemini outage."""
    if _probe_gemini_endpoint():
        return _make_status(internet_available=True, gemini_available=True)

    internet_ok = _probe_tcp_internet()
    return _make_status(internet_available=internet_ok, gemini_available=False)


def get_connectivity_status(*, force_refresh: bool = False) -> ConnectivityStatus:
    """Return cached connectivity status, refreshing after a short TTL."""
    global _CACHED_STATUS
    now = time.monotonic()
    with _CACHE_LOCK:
        if not force_refresh and _CACHED_STATUS is not None:
            ttl = (
                _ONLINE_CACHE_TTL_SECONDS
                if _CACHED_STATUS.can_use_gemini
                else _DEGRADED_CACHE_TTL_SECONDS
            )
            if (now - _CACHED_STATUS.checked_at) < ttl:
                return _CACHED_STATUS

    fresh = probe_connectivity()
    with _CACHE_LOCK:
        _CACHED_STATUS = fresh
    return fresh


def invalidate_connectivity_cache() -> None:
    """Clear the cached connectivity probe so the next check re-evaluates."""
    global _CACHED_STATUS
    with _CACHE_LOCK:
        _CACHED_STATUS = None


def _iter_exception_chain(error: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _redact_sensitive(text: str) -> str:
    return _SECRET_REDACT_RE.sub("[REDACTED]", text)


def classify_and_format_error(error: BaseException) -> tuple[str, bool]:
    """Translate raw network/Gemini exceptions into safe user-facing messages.

    Returns `(user_message, is_connectivity_issue)`.
    """
    global _CACHED_STATUS
    chain = _iter_exception_chain(error)
    joined_lower = " ".join(str(exc).lower() for exc in chain)

    is_transport_error = any(
        isinstance(exc, (socket.gaierror, TimeoutError, ConnectionError, urllib.error.URLError))
        for exc in chain
    ) or any(pattern in joined_lower for pattern in _NETWORK_ERROR_PATTERNS)

    if is_transport_error:
        internet_ok = _probe_tcp_internet()
        updated = _make_status(internet_available=internet_ok, gemini_available=False)
        with _CACHE_LOCK:
            _CACHED_STATUS = updated
        if not internet_ok:
            return OFFLINE_ACTION_MESSAGE, True
        return GEMINI_UNAVAILABLE_MESSAGE, True

    is_gemini_outage = any(pattern in joined_lower for pattern in _GEMINI_UNAVAILABLE_PATTERNS)
    if is_gemini_outage:
        updated = _make_status(internet_available=True, gemini_available=False)
        with _CACHE_LOCK:
            _CACHED_STATUS = updated
        return GEMINI_UNAVAILABLE_MESSAGE, True

    cleaned = _redact_sensitive(str(error).strip() or type(error).__name__)
    return cleaned, False
