"""Per-session UI state management with isolation across browser sessions and corpora."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any
from uuid import uuid4


_SESSION_ID_KEY = "ui_session_id"
_ACTIVE_CORPUS_KEY = "active_corpus_id"
_CHAT_HISTORIES_KEY = "chat_histories"


def _resolve_state(state: MutableMapping[str, Any] | None = None) -> MutableMapping[str, Any]:
    if state is not None:
        return state
    import streamlit as st

    return st.session_state


def get_session_id(state: MutableMapping[str, Any] | None = None) -> str:
    """Return a stable, unique ID for the current UI session."""
    store = _resolve_state(state)
    session_id = store.get(_SESSION_ID_KEY)
    if not isinstance(session_id, str) or not session_id:
        session_id = uuid4().hex
        store[_SESSION_ID_KEY] = session_id
    return session_id


def get_active_corpus_id(
    available_corpus_ids: list[str] | None = None,
    state: MutableMapping[str, Any] | None = None,
) -> str | None:
    """Return the active corpus ID, falling back cleanly if unavailable."""
    store = _resolve_state(state)
    current = store.get(_ACTIVE_CORPUS_KEY)
    if available_corpus_ids is not None:
        if current in available_corpus_ids:
            return current
        selected = available_corpus_ids[0] if available_corpus_ids else None
        store[_ACTIVE_CORPUS_KEY] = selected
        return selected
    return current


def set_active_corpus_id(
    corpus_id: str | None,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Select the active corpus for the current session."""
    store = _resolve_state(state)
    store[_ACTIVE_CORPUS_KEY] = corpus_id


def get_chat_history(
    corpus_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return a copy of the chat message list isolated to one corpus and session."""
    store = _resolve_state(state)
    histories = store.setdefault(_CHAT_HISTORIES_KEY, {})
    return list(histories.get(corpus_id, []))


def append_chat_message(
    corpus_id: str,
    message: dict[str, Any],
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Append a message dict to the active session's corpus-scoped chat history."""
    store = _resolve_state(state)
    histories = store.setdefault(_CHAT_HISTORIES_KEY, {})
    histories.setdefault(corpus_id, []).append(dict(message))


def clear_chat_history(
    corpus_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Clear the active session's chat history for one corpus."""
    store = _resolve_state(state)
    histories = store.get(_CHAT_HISTORIES_KEY)
    if isinstance(histories, dict):
        histories.pop(corpus_id, None)
