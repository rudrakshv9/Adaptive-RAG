"""Runtime settings, environment diagnostics, and safe API client construction."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import MutableMapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.ingestion.pdf_loader import is_tesseract_available
from src.retrieval.index import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_DIMENSIONS,
    DEFAULT_MODEL as DEFAULT_EMBEDDING_MODEL,
    DEFAULT_REQUEST_INTERVAL_SECONDS,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SETTINGS_FILE = PROJECT_ROOT / "data" / "ui_settings.json"
_SETTINGS_STATE_KEY = "ui_app_settings"
_API_KEY_STATE_KEY = "ui_runtime_api_key"


@dataclass
class AppSettings:
    """User-configurable pipeline and retrieval defaults (no secrets)."""

    generation_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = DEFAULT_DIMENSIONS
    default_top_k: int = 8
    default_chunk_size: int = 500
    default_overlap: int = 100
    default_batch_size: int = DEFAULT_BATCH_SIZE
    default_request_interval: float = DEFAULT_REQUEST_INTERVAL_SECONDS
    default_group_size: int = 1
    default_max_attempts: int = 4
    ocr_dpi: int = 300
    use_answer_cache: bool = True

    def validate(self) -> None:
        if not self.generation_model.strip():
            raise ValueError("Generation model must be non-empty.")
        if not self.embedding_model.strip():
            raise ValueError("Embedding model must be non-empty.")
        if self.embedding_dimensions < 1:
            raise ValueError("Embedding dimensions must be positive.")
        if self.default_top_k < 1:
            raise ValueError("Default top-k must be positive.")
        if self.default_chunk_size < 1:
            raise ValueError("Default chunk size must be positive.")
        if self.default_overlap < 0 or self.default_overlap >= self.default_chunk_size:
            raise ValueError("Overlap must be between 0 and chunk size - 1.")
        if self.default_batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if self.default_request_interval < 0:
            raise ValueError("Request interval cannot be negative.")
        if self.default_group_size < 1 or self.default_group_size > 4:
            raise ValueError("Graph extraction group size must be between 1 and 4.")
        if self.default_max_attempts < 1:
            raise ValueError("Max attempts must be at least 1.")
        if self.ocr_dpi < 72:
            raise ValueError("OCR DPI must be at least 72.")


def _resolve_state(state: MutableMapping[str, Any] | None = None) -> MutableMapping[str, Any]:
    if state is not None:
        return state
    import streamlit as st

    return st.session_state


def load_default_settings(settings_path: Path | None = None) -> AppSettings:
    """Build AppSettings from environment variables and optional saved UI preferences."""
    load_dotenv(PROJECT_ROOT / ".env")
    defaults = AppSettings(
        generation_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        embedding_dimensions=int(
            os.getenv("GEMINI_EMBEDDING_DIMENSIONS", str(DEFAULT_DIMENSIONS))
        ),
    )

    path = Path(settings_path or DEFAULT_SETTINGS_FILE)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = asdict(defaults)
                for key in merged:
                    if key in raw:
                        merged[key] = raw[key]
                candidate = AppSettings(**merged)
                candidate.validate()
                return candidate
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    return defaults


def save_settings_file(
    settings: AppSettings,
    settings_path: Path | None = None,
) -> Path:
    """Persist non-secret UI settings atomically."""
    settings.validate()
    path = Path(settings_path or DEFAULT_SETTINGS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(asdict(settings), indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def get_settings(
    state: MutableMapping[str, Any] | None = None,
    *,
    settings_path: Path | None = None,
) -> AppSettings:
    """Return session-scoped AppSettings, initializing from defaults if absent."""
    store = _resolve_state(state)
    current = store.get(_SETTINGS_STATE_KEY)
    if isinstance(current, AppSettings):
        return current
    loaded = load_default_settings(settings_path=settings_path)
    store[_SETTINGS_STATE_KEY] = loaded
    return loaded


def update_settings(
    settings: AppSettings,
    state: MutableMapping[str, Any] | None = None,
    *,
    persist: bool = False,
    settings_path: Path | None = None,
) -> AppSettings:
    """Validate and store updated AppSettings in the session (and optionally disk)."""
    settings.validate()
    store = _resolve_state(state)
    store[_SETTINGS_STATE_KEY] = settings
    if persist:
        save_settings_file(settings, settings_path=settings_path)
    return settings


def set_runtime_api_key(
    api_key: str | None,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Store an optional session-only Gemini API key override (never written to disk)."""
    store = _resolve_state(state)
    cleaned = (api_key or "").strip()
    if cleaned:
        store[_API_KEY_STATE_KEY] = cleaned
    else:
        store.pop(_API_KEY_STATE_KEY, None)


def get_runtime_api_key(
    state: MutableMapping[str, Any] | None = None,
) -> str | None:
    """Return session-only Gemini API key override if configured."""
    store = _resolve_state(state)
    value = store.get(_API_KEY_STATE_KEY)
    return value if isinstance(value, str) and value.strip() else None


def get_api_key_fingerprint(
    state: MutableMapping[str, Any] | None = None,
) -> str:
    """Return a non-reversible fingerprint representing which API key source is active."""
    runtime_key = get_runtime_api_key(state)
    if runtime_key:
        digest = hashlib.sha256(runtime_key.encode("utf-8")).hexdigest()[:12]
        return f"session:{digest}"
    load_dotenv(PROJECT_ROOT / ".env")
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if env_key:
        digest = hashlib.sha256(env_key.encode("utf-8")).hexdigest()[:12]
        return f"env:{digest}"
    return "missing"


def get_environment_status(
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Report non-secret availability of Gemini credentials and local OCR."""
    load_dotenv(PROJECT_ROOT / ".env")
    runtime_key = get_runtime_api_key(state)
    env_configured = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return {
        "api_key_configured": bool(runtime_key or env_configured),
        "api_key_source": (
            "session" if runtime_key else ("environment" if env_configured else "missing")
        ),
        "tesseract_available": is_tesseract_available(),
    }


def build_gemini_client(api_key: str | None = None):
    """Lazily construct a google.genai.Client using session override or environment."""
    from google import genai

    if api_key and api_key.strip():
        return genai.Client(api_key=api_key.strip())
    load_dotenv(PROJECT_ROOT / ".env")
    return genai.Client()
