"""Settings page: essential credentials & model defaults with collapsible advanced parameters."""

from __future__ import annotations

import streamlit as st

from src.ui.services.settings_service import (
    DEFAULT_SETTINGS_FILE,
    AppSettings,
    get_environment_status,
    get_runtime_api_key,
    get_settings,
    set_runtime_api_key,
    update_settings,
)
from src.ui.ui_kit import (
    hairline_list,
    page_header,
    section_heading,
    status_dot_html,
)


def render() -> None:
    env_status = get_environment_status()
    settings = get_settings()

    page_header(
        "Settings",
        "API credentials, model defaults, and environment diagnostics.",
        meta=f"key:{env_status['api_key_source']}",
    )

    section_heading("Gemini API key", caption="Stored in browser session memory only")
    with st.form("session_api_key_form", clear_on_submit=True):
        api_key_input = st.text_input(
            "Gemini API Key (Masked)",
            type="password",
            placeholder="Paste key to override .env for this session only",
        )
        b1, b2, _ = st.columns([1.2, 1.2, 1.6])
        with b1:
            set_clicked = st.form_submit_button("Apply Session Key", type="primary", width="stretch")
        with b2:
            clear_clicked = st.form_submit_button("Clear Session Key", width="stretch")

        if set_clicked:
            if api_key_input.strip():
                set_runtime_api_key(api_key_input)
                st.success("Applied session-scoped API key override.")
                st.rerun()
            else:
                st.warning("Enter a non-empty API key.")
        elif clear_clicked:
            if get_runtime_api_key():
                set_runtime_api_key(None)
                st.success("Cleared session API key override.")
                st.rerun()
            else:
                st.info("No session override was active.")

    section_heading("Models & defaults")
    with st.form("pipeline_settings_form"):
        m1, m2 = st.columns(2)
        with m1:
            generation_model = st.text_input("Generation / Extraction Model", value=settings.generation_model)
        with m2:
            embedding_model = st.text_input("Embedding Model", value=settings.embedding_model)

        with st.expander("Advanced retrieval, chunking & rate-limit settings", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                embedding_dimensions = st.number_input("Embedding Dimensions", min_value=1, max_value=3072, value=int(settings.embedding_dimensions))
                default_top_k = st.number_input("Default Top-K", min_value=1, max_value=32, value=int(settings.default_top_k))
                default_chunk_size = st.number_input("Chunk Size (words)", min_value=50, max_value=4000, value=int(settings.default_chunk_size))
                default_overlap = st.number_input("Chunk Overlap (words)", min_value=0, max_value=2000, value=int(settings.default_overlap))
                ocr_dpi = st.number_input("OCR DPI", min_value=72, max_value=600, value=int(settings.ocr_dpi))
            with c2:
                default_batch_size = st.number_input("Embedding Batch Size", min_value=1, max_value=128, value=int(settings.default_batch_size))
                default_request_interval = st.number_input("Embedding Interval (s)", min_value=0.0, max_value=300.0, value=float(settings.default_request_interval))
                default_group_size = st.number_input("Extraction Group Size", min_value=1, max_value=4, value=int(settings.default_group_size))
                default_max_attempts = st.number_input("Max API Attempts", min_value=1, max_value=10, value=int(settings.default_max_attempts))
                use_answer_cache = st.checkbox("Enable Per-Corpus Answer Cache", value=bool(settings.use_answer_cache))

            persist_file = st.checkbox("Persist non-secret defaults to data/ui_settings.json", value=False)

        if st.form_submit_button("Save Configuration", type="primary"):
            candidate = AppSettings(
                generation_model=generation_model.strip(),
                embedding_model=embedding_model.strip(),
                embedding_dimensions=int(embedding_dimensions),
                default_top_k=int(default_top_k),
                default_chunk_size=int(default_chunk_size),
                default_overlap=int(default_overlap),
                default_batch_size=int(default_batch_size),
                default_request_interval=float(default_request_interval),
                default_group_size=int(default_group_size),
                default_max_attempts=int(default_max_attempts),
                ocr_dpi=int(ocr_dpi),
                use_answer_cache=bool(use_answer_cache),
            )
            try:
                update_settings(candidate, persist=persist_file)
                st.success("Saved settings." + (" Persisted to disk." if persist_file else ""))
                st.rerun()
            except ValueError as error:
                st.error(str(error))

    with st.expander("Environment diagnostics", expanded=False):
        hairline_list([
            (
                "Gemini credentials",
                status_dot_html(
                    f"Configured ({env_status['api_key_source']})" if env_status["api_key_configured"] else "Missing",
                    "success" if env_status["api_key_configured"] else "error",
                ),
            ),
            (
                "Tesseract OCR",
                status_dot_html(
                    "Available" if env_status["tesseract_available"] else "Unavailable",
                    "success" if env_status["tesseract_available"] else "warning",
                ),
            ),
            ("Config file", str(DEFAULT_SETTINGS_FILE)),
        ])
