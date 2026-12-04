"""Minimalist white navigation shell inspired by Ollama."""

from __future__ import annotations

import html

import streamlit as st

from src.ui.config import APP_NAME, APP_VERSION, COLORS
from src.ui.services.connectivity_service import get_connectivity_status
from src.ui.services.corpus_manager import discover_corpora
from src.ui.services.job_manager import get_job_manager
from src.ui.services.session_service import (
    get_active_corpus_id,
    get_session_id,
    set_active_corpus_id,
)
from src.ui.services.settings_service import get_environment_status
from src.ui.ui_kit import get_workspace_dirs


NAV_PAGES = [
    "Dashboard",
    "Document Ingestion",
    "Vector Index",
    "Graph Extraction",
    "Knowledge Graph",
    "Chat",
    "Evaluation",
    "Corpora",
    "Settings",
]


def _select_page(page: str) -> None:
    st.session_state["active_page"] = page


def render_sidebar() -> str:
    """Render the clean monochrome navigation sidebar and return the active page name."""
    valid_pages = set(NAV_PAGES)
    if not st.session_state.get("_qp_initialized"):
        st.session_state["_qp_initialized"] = True
        qp_page = st.query_params.get("page")
        if isinstance(qp_page, str) and qp_page in valid_pages:
            st.session_state["active_page"] = qp_page
        qp_corpus = st.query_params.get("corpus")
        if isinstance(qp_corpus, str) and qp_corpus:
            set_active_corpus_id(qp_corpus)

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpora = discover_corpora(
        corpora_dir,
        include_legacy=True,
        legacy_dir=legacy_dir,
    )
    env_status = get_environment_status()
    conn = get_connectivity_status()
    jobs = get_job_manager().list_jobs(owner_session_id=get_session_id())
    active_jobs = sum(1 for j in jobs if j["status"] in {"queued", "running"})

    with st.sidebar:
        st.markdown(
            f"""
            <div class="ol-brand">
                <span class="ol-brand-name">{html.escape(APP_NAME)}</span>
                <span class="ol-brand-ver">v{html.escape(APP_VERSION)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if corpora:
            ids = [item["name"] for item in corpora]
            by_id = {item["name"]: item for item in corpora}
            active_id = get_active_corpus_id(ids)
            selector_key = "sidebar_corpus_selector"
            if active_id in ids and st.session_state.get(selector_key) != active_id:
                st.session_state[selector_key] = active_id

            def _on_corpus_change() -> None:
                set_active_corpus_id(st.session_state.get(selector_key))

            st.selectbox(
                "Workspace",
                options=ids,
                format_func=lambda cid: (
                    f"{by_id[cid]['display_name']} (Legacy)"
                    if by_id[cid]["is_legacy"]
                    else by_id[cid]["display_name"]
                ),
                key=selector_key,
                on_change=_on_corpus_change,
            )
        else:
            st.caption("No workspaces")

        st.markdown('<div class="ol-sb-divider"></div>', unsafe_allow_html=True)

        for idx, page in enumerate(NAV_PAGES):
            if idx == 7:
                st.markdown('<div class="ol-sb-divider"></div>', unsafe_allow_html=True)
            is_active = st.session_state["active_page"] == page
            st.button(
                page,
                key=f"nav_{page.lower().replace(' ', '_')}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_select_page,
                args=(page,),
            )

        api_dot = COLORS["success"] if env_status["api_key_configured"] else COLORS["error"]
        api_text = "Ready" if env_status["api_key_configured"] else "Missing"
        net_dot = {
            "online": COLORS["success"],
            "offline": COLORS["error"],
            "gemini_unavailable": COLORS["warning"],
        }.get(conn.state, COLORS["subtle"])
        job_text = f"{active_jobs} running" if active_jobs else "Idle"
        job_dot = COLORS["text"] if active_jobs else COLORS["subtle"]

        st.markdown(
            f"""
            <div class="ol-sb-status">
                <div class="ol-sb-status-row">
                    <span>Network</span>
                    <span><span class="ol-dot" style="background:{net_dot}"></span>{html.escape(conn.label)}</span>
                </div>
                <div class="ol-sb-status-row">
                    <span>Gemini API</span>
                    <span><span class="ol-dot" style="background:{api_dot}"></span>{api_text}</span>
                </div>
                <div class="ol-sb-status-row">
                    <span>Jobs</span>
                    <span><span class="ol-dot" style="background:{job_dot}"></span>{job_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return st.session_state["active_page"]
