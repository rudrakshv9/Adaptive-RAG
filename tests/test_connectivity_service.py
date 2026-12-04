"""Unit tests for centralized connectivity detection, caching, and error translation."""

from __future__ import annotations

import socket
import time
import urllib.error
from pathlib import Path

import pytest

from src.ui.services import connectivity_service as cs
from src.ui.services.corpus_manager import create_corpus
from src.ui.services.job_manager import JobManager, submit_vector_index_job
from src.ui.services.settings_service import AppSettings


@pytest.fixture(autouse=True)
def _reset_cache():
    cs.invalidate_connectivity_cache()
    yield
    cs.invalidate_connectivity_cache()


def test_connectivity_online_state(monkeypatch):
    monkeypatch.setattr(cs, "_probe_gemini_endpoint", lambda timeout=1.8: True)
    monkeypatch.setattr(cs, "_probe_tcp_internet", lambda timeout=1.2: False)

    status = cs.get_connectivity_status()
    assert status.state == "online"
    assert status.internet_available is True
    assert status.gemini_available is True
    assert status.can_use_gemini is True
    assert status.label == "Online"
    assert status.message is None


def test_connectivity_offline_state(monkeypatch):
    monkeypatch.setattr(cs, "_probe_gemini_endpoint", lambda timeout=1.8: False)
    monkeypatch.setattr(cs, "_probe_tcp_internet", lambda timeout=1.2: False)

    status = cs.get_connectivity_status()
    assert status.state == "offline"
    assert status.internet_available is False
    assert status.gemini_available is False
    assert status.can_use_gemini is False
    assert status.label == "No Internet Connection"
    assert status.message == "Connect to the internet to use this feature."


def test_connectivity_handles_dns_and_timeout_gracefully(monkeypatch):
    def _raise_dns(req, timeout=1.8):
        raise urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))

    def _raise_timeout(addr, timeout=1.2):
        raise TimeoutError("timed out")

    monkeypatch.setattr(cs.urllib.request, "urlopen", _raise_dns)
    monkeypatch.setattr(cs.socket, "create_connection", _raise_timeout)

    status = cs.probe_connectivity()
    assert status.state == "offline"
    assert "11001" not in (status.message or "")
    assert "getaddrinfo" not in (status.message or "")


def test_connectivity_distinguishes_gemini_unavailable_from_offline(monkeypatch):
    def _raise_503(req, timeout=1.8):
        raise urllib.error.HTTPError(
            req.full_url,
            503,
            "Service Unavailable",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr(cs.urllib.request, "urlopen", _raise_503)
    monkeypatch.setattr(cs, "_probe_tcp_internet", lambda timeout=1.2: True)

    status = cs.get_connectivity_status()
    assert status.state == "gemini_unavailable"
    assert status.internet_available is True
    assert status.gemini_available is False
    assert status.can_use_gemini is False
    assert status.message == "Unable to reach the Gemini service. Please try again later."


def test_connectivity_caches_short_ttl_and_recovers(monkeypatch):
    probes = {"calls": 0, "online": False}

    def _fake_probe():
        probes["calls"] += 1
        return cs._make_status(
            internet_available=probes["online"],
            gemini_available=probes["online"],
        )

    monkeypatch.setattr(cs, "probe_connectivity", _fake_probe)
    monkeypatch.setattr(cs, "_DEGRADED_CACHE_TTL_SECONDS", 0.05)

    s1 = cs.get_connectivity_status()
    s2 = cs.get_connectivity_status()
    assert s1.state == "offline"
    assert s2.state == "offline"
    assert probes["calls"] == 1

    # Simulate internet recovery after short degraded TTL expires.
    probes["online"] = True
    time.sleep(0.07)
    s3 = cs.get_connectivity_status()
    assert s3.state == "online"
    assert s3.can_use_gemini is True
    assert probes["calls"] == 2


def test_classify_error_sanitizes_dns_and_secrets(monkeypatch):
    monkeypatch.setattr(cs, "_probe_tcp_internet", lambda timeout=1.2: False)

    msg, is_conn = cs.classify_and_format_error(
        RuntimeError("[Errno 11001] getaddrinfo failed with key=AIzaSySecretToken123456")
    )
    assert is_conn is True
    assert msg == "Connect to the internet to use this feature."
    assert "AIzaSySecretToken123456" not in msg
    assert "getaddrinfo" not in msg

    monkeypatch.setattr(cs, "_probe_tcp_internet", lambda timeout=1.2: True)
    msg_gemini, is_conn_g = cs.classify_and_format_error(TimeoutError("timed out"))
    assert is_conn_g is True
    assert msg_gemini == "Unable to reach the Gemini service. Please try again later."

    msg_other, is_conn_o = cs.classify_and_format_error(
        ValueError("Invalid key AIzaSySecretToken123456 supplied")
    )
    assert is_conn_o is False
    assert "AIzaSySecretToken123456" not in msg_other
    assert "[REDACTED]" in msg_other


def test_job_manager_handles_mid_job_connectivity_loss(tmp_path, monkeypatch):
    corpora_dir = tmp_path / "corpora"
    paths = create_corpus("offline_drop", corpora_dir)
    paths.chunks.write_text(
        '[{"chunk_id": "c1", "source": "doc.pdf", "page": 1, "text": "pump"}]',
        encoding="utf-8",
    )

    class _DroppingModels:
        def embed_content(self, **kwargs):
            raise socket.gaierror(11001, "getaddrinfo failed")

    monkeypatch.setattr(
        "src.ui.services.job_manager.build_gemini_client",
        lambda api_key=None: type("C", (), {"models": _DroppingModels()})(),
    )
    monkeypatch.setattr(cs, "_probe_tcp_internet", lambda timeout=1.2: False)

    manager = JobManager(max_workers=1)
    try:
        jid = submit_vector_index_job(
            manager,
            owner_session_id="sess1",
            corpus_id="offline_drop",
            settings=AppSettings(embedding_dimensions=2, default_request_interval=0.0),
            corpora_dir=corpora_dir,
        )
        deadline = time.time() + 5.0
        snap = None
        while time.time() < deadline:
            snap = manager.get_job(jid, owner_session_id="sess1")
            if snap and snap["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)

        assert snap is not None
        assert snap["status"] == "failed"
        assert snap["error"] == "Connect to the internet to use this feature."
        assert "getaddrinfo" not in (snap["error"] or "")
    finally:
        manager.shutdown(wait=True)
