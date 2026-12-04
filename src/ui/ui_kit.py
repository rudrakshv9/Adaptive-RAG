"""Minimalist monochrome UI primitives and workspace helpers."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from src.ui.config import COLORS
from src.ui.services.corpus_manager import discover_corpora
from src.ui.services.job_manager import get_job_manager
from src.ui.services.session_service import (
    get_active_corpus_id,
    get_session_id,
)


def get_workspace_dirs() -> tuple[Path | None, Path | None, Path | None]:
    """Return optional test/workspace directory overrides from session_state."""
    corpora_dir = st.session_state.get("_ui_corpora_dir")
    legacy_dir = st.session_state.get("_ui_legacy_dir")
    evaluation_dir = st.session_state.get("_ui_evaluation_dir")
    return (
        Path(corpora_dir) if corpora_dir else None,
        Path(legacy_dir) if legacy_dir else None,
        Path(evaluation_dir) if evaluation_dir else None,
    )


def get_active_corpus() -> dict[str, Any] | None:
    """Resolve the active corpus summary from session state."""
    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpora = discover_corpora(
        corpora_dir,
        include_legacy=True,
        legacy_dir=legacy_dir,
    )
    if not corpora:
        return None
    ids = [item["name"] for item in corpora]
    by_id = {item["name"]: item for item in corpora}
    active_id = get_active_corpus_id(ids)
    return by_id.get(active_id)


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def status_dot_html(label: str, tone: str = "neutral") -> str:
    """Return an unobtrusive status dot and plain text label."""
    dot_color = {
        "success": COLORS["success"],
        "warning": COLORS["warning"],
        "error": COLORS["error"],
        "dark": COLORS["text"],
        "neutral": COLORS["subtle"],
    }.get(tone, COLORS["subtle"])
    return (
        f'<span class="ol-status">'
        f'<span class="ol-dot" style="background:{dot_color};margin-right:0;"></span>'
        f"{html.escape(label)}"
        f"</span>"
    )


def page_header(
    title: str,
    subtitle: str,
    *,
    meta: str | None = None,
) -> None:
    """Render an understated page heading with subtitle and optional monospace metadata."""
    meta_html = f'<div class="ol-header-meta">{html.escape(meta)}</div>' if meta else ""
    st.title(title)
    st.markdown(
        f'<div class="ol-header">'
        f'<p class="ol-subtitle">{html.escape(subtitle)}</p>'
        f"{meta_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def section_heading(title: str, *, caption: str | None = None) -> None:
    cap_html = (
        f'<span class="ol-section-caption">{html.escape(caption)}</span>'
        if caption
        else ""
    )
    st.markdown(
        f'<div class="ol-section-head">'
        f'<span class="ol-section-title">{html.escape(title)}</span>'
        f"{cap_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def metric_row(items: list[tuple[Any, str]]) -> None:
    """Render borderless Ollama-style typographic summary values."""
    cells = "".join(
        f'<div><div class="ol-metric-val">{html.escape(str(value))}</div>'
        f'<div class="ol-metric-label">{html.escape(str(label))}</div></div>'
        for value, label in items
    )
    st.markdown(f'<div class="ol-metrics">{cells}</div>', unsafe_allow_html=True)


def hairline_list(rows: list[tuple[str, str]]) -> None:
    """Render a clean list separated by 1px horizontal hairlines."""
    body = "".join(
        f'<div class="ol-list-row">'
        f'<span class="ol-list-key">{html.escape(str(k))}</span>'
        f'<span class="ol-list-val">{v if v.startswith("<span ") else html.escape(str(v))}</span>'
        f"</div>"
        for k, v in rows
    )
    st.markdown(f'<div class="ol-list">{body}</div>', unsafe_allow_html=True)


def callout(message: str, *, tone: str = "neutral") -> None:
    cls = {
        "success": "ol-note ol-note-success",
        "warning": "ol-note ol-note-warning",
        "error": "ol-note ol-note-error",
    }.get(tone, "ol-note")
    st.markdown(f'<div class="{cls}">{html.escape(message)}</div>', unsafe_allow_html=True)


def empty_banner(
    title: str,
    body: str,
    *,
    action_label: str | None = None,
    target_page: str | None = None,
    key: str | None = None,
) -> None:
    st.markdown(
        f'<div class="ol-empty">'
        f'<div class="ol-empty-title">{html.escape(title)}</div>'
        f'<div class="ol-empty-body">{html.escape(body)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    if action_label and target_page:
        col_l, col_mid, col_r = st.columns([1.4, 1.5, 1.4])
        with col_mid:
            if st.button(action_label, key=key or f"goto_{target_page}", width="stretch"):
                st.session_state["active_page"] = target_page
                st.rerun()


def _job_tone(status: str) -> str:
    return {
        "completed": "success",
        "running": "dark",
        "queued": "warning",
        "cancelled": "neutral",
        "failed": "error",
    }.get(status, "neutral")


def _render_job_rows(
    *,
    corpus_id: str | None,
    job_types: set[str] | None,
    key_prefix: str,
) -> None:
    manager = get_job_manager()
    session_id = get_session_id()
    jobs = manager.list_jobs(owner_session_id=session_id, corpus_id=corpus_id)
    if job_types is not None:
        jobs = [job for job in jobs if job["job_type"] in job_types]

    active_ids = {job["job_id"] for job in jobs if job["status"] in {"queued", "running"}}
    watch_key = f"_watched_jobs_{key_prefix}"
    previously_active = set(st.session_state.get(watch_key, []))
    st.session_state[watch_key] = sorted(active_ids)

    if previously_active - active_ids:
        st.rerun()

    if not jobs:
        return

    for job in jobs[:5]:
        status = job["status"]
        tone = _job_tone(status)
        with st.container(border=True):
            c_info, c_act = st.columns([5, 1], vertical_alignment="center")
            with c_info:
                badge = status_dot_html(status.capitalize(), tone)
                st.markdown(
                    f"**{html.escape(job['title'])}** &nbsp; {badge}  \n"
                    f"<span class='ol-mono'>{html.escape(job['message'])}</span>",
                    unsafe_allow_html=True,
                )
            with c_act:
                if status in {"queued", "running"}:
                    if st.button(
                        "Cancel",
                        key=f"{key_prefix}_cancel_{job['job_id']}",
                        width="stretch",
                    ):
                        manager.cancel_job(job["job_id"], owner_session_id=session_id)
                        st.rerun()

            if status in {"queued", "running"}:
                st.progress(float(job.get("progress") or 0.0))
            elif status == "completed" and isinstance(job.get("result"), dict):
                summary_parts = [f"{k}={v}" for k, v in job["result"].items() if not isinstance(v, (dict, list))]
                if summary_parts:
                    st.caption("Completed: " + " · ".join(summary_parts))
            elif status == "failed" and job.get("error"):
                st.error(job["error"])

            if job.get("logs"):
                with st.expander("Logs", expanded=status == "running"):
                    st.code("\n".join(job["logs"][-40:]), language="text")


def job_drawer(
    *,
    corpus_id: str | None = None,
    job_types: set[str] | None = None,
    key_prefix: str = "jobs",
    heading: str | None = None,
) -> bool:
    """Render session-scoped jobs only when relevant; returns True if any jobs exist."""
    manager = get_job_manager()
    session_id = get_session_id()
    jobs = manager.list_jobs(owner_session_id=session_id, corpus_id=corpus_id)
    if job_types is not None:
        jobs = [job for job in jobs if job["job_type"] in job_types]
    if not jobs:
        return False

    if heading:
        section_heading(heading)
    has_active = any(job["status"] in {"queued", "running"} for job in jobs)

    if has_active:
        @st.fragment(run_every=1.0)
        def _live() -> None:
            _render_job_rows(corpus_id=corpus_id, job_types=job_types, key_prefix=key_prefix)

        _live()
    else:
        _render_job_rows(corpus_id=corpus_id, job_types=job_types, key_prefix=key_prefix)
    return True
