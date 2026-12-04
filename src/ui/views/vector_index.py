"""Vector Index page: simple index coverage and single build/update workflow."""

from __future__ import annotations

import streamlit as st

from src.retrieval.index import _fingerprint
from src.ui.services.connectivity_service import get_connectivity_status
from src.ui.services.corpus_manager import read_corpus_json, resolve_corpus_paths
from src.ui.services.job_manager import get_job_manager, submit_vector_index_job
from src.ui.services.session_service import get_session_id
from src.ui.services.settings_service import get_environment_status, get_settings
from src.ui.ui_kit import (
    callout,
    empty_banner,
    get_active_corpus,
    get_workspace_dirs,
    hairline_list,
    job_drawer,
    metric_row,
    page_header,
    status_dot_html,
)


def render() -> None:
    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpus = get_active_corpus()
    settings = get_settings()
    env_status = get_environment_status()

    if corpus is None:
        page_header("Vector Index", "Build vector embeddings for semantic retrieval.")
        empty_banner("No workspace selected", "Create or select a workspace first.", action_label="Open Corpora", target_page="Corpora")
        return

    paths = resolve_corpus_paths(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
    chunks = read_corpus_json(paths.chunks)
    if not isinstance(chunks, list) or not chunks:
        page_header("Vector Index", "Build vector embeddings for semantic retrieval.", meta=corpus["display_name"])
        empty_banner(
            "No source chunks available",
            "Run Document Ingestion to create chunks before building the vector index.",
            action_label="Open Document Ingestion",
            target_page="Document Ingestion",
            key="vi_goto_ingest",
        )
        return

    index_data = read_corpus_json(paths.vector_index)
    same_config = (
        isinstance(index_data, dict)
        and index_data.get("format_version") == 1
        and index_data.get("model") == settings.embedding_model
        and index_data.get("dimensions") == settings.embedding_dimensions
    )
    entries = index_data.get("entries", {}) if isinstance(index_data, dict) else {}
    previous = entries if same_config and isinstance(entries, dict) else {}

    reusable_count = 0
    pending_count = 0
    for chunk in chunks:
        fp = _fingerprint(chunk, settings.embedding_model, settings.embedding_dimensions)
        cached = previous.get(chunk["chunk_id"])
        vec = cached.get("embedding") if isinstance(cached, dict) else None
        if isinstance(cached, dict) and cached.get("fingerprint") == fp and isinstance(vec, list) and len(vec) == settings.embedding_dimensions:
            reusable_count += 1
        else:
            pending_count += 1

    page_header(
        "Vector Index",
        "Manage semantic embeddings for hybrid vector and graph retrieval.",
        meta=corpus["display_name"],
    )

    metric_row([
        (len(chunks), "Total chunks"),
        (reusable_count, "Indexed & current"),
        (pending_count, "Pending update"),
    ])

    conn = get_connectivity_status() if pending_count > 0 else None
    if pending_count > 0 and not env_status["api_key_configured"]:
        callout("Gemini API key is missing. Configure one in Settings before embedding pending chunks.", tone="error")
    elif pending_count > 0 and conn is not None and not conn.can_use_gemini:
        callout(f"{conn.label} — {conn.message}", tone="warning" if conn.state == "offline" else "error")
    elif isinstance(index_data, dict) and not same_config:
        callout("Current settings differ from stored index model/dimensions; rebuilding will regenerate embeddings.", tone="warning")

    with st.form(f"vector_index_form_{corpus['name']}"):
        requires_confirm = corpus["is_legacy"] or (isinstance(index_data, dict) and not same_config)
        confirmed = True
        if requires_confirm:
            confirmed = st.checkbox("Confirm modifying or rebuilding the existing vector index", value=False)

        with st.expander("Advanced index settings", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                batch_size = st.number_input("Batch Size", min_value=1, max_value=128, value=int(settings.default_batch_size))
            with c2:
                request_interval = st.number_input("Request Interval (s)", min_value=0.0, max_value=300.0, value=float(settings.default_request_interval))
            st.caption(f"Target model: `{settings.embedding_model}` ({settings.embedding_dimensions} dims)")

        offline_blocked = pending_count > 0 and conn is not None and not conn.can_use_gemini
        disabled = (pending_count > 0 and not env_status["api_key_configured"]) or offline_blocked
        if st.form_submit_button("Build / Update Vector Index", type="primary", disabled=disabled):
            if offline_blocked and conn is not None:
                st.error(conn.message)
            elif not confirmed:
                st.error("Please confirm modifying the existing vector index.")
            else:
                try:
                    job_id = submit_vector_index_job(
                        get_job_manager(),
                        owner_session_id=get_session_id(),
                        corpus_id=corpus["name"],
                        settings=settings,
                        batch_size=int(batch_size),
                        request_interval=float(request_interval),
                        corpora_dir=corpora_dir,
                        legacy_dir=legacy_dir,
                    )
                    st.success(f"Submitted vector index job {job_id}.")
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

    job_drawer(
        corpus_id=corpus["name"],
        job_types={"vector_index"},
        key_prefix=f"vector_jobs_{corpus['name']}",
        heading="Indexing progress",
    )

    if isinstance(index_data, dict):
        with st.expander("Index metadata & indexed chunks", expanded=False):
            hairline_list([
                ("Stored model", str(index_data.get("model"))),
                ("Dimensions", str(index_data.get("dimensions"))),
                ("Stored entries", str(len(entries) if isinstance(entries, dict) else 0)),
                ("Config parity", status_dot_html("Matches settings" if same_config else "Differs", "success" if same_config else "warning")),
            ])
            if isinstance(entries, dict) and entries:
                rows = [
                    {
                        "Chunk ID": cid,
                        "Source": entry.get("source"),
                        "Page": entry.get("page"),
                        "Dims": len(entry.get("embedding", [])) if isinstance(entry.get("embedding"), list) else 0,
                    }
                    for cid, entry in list(entries.items())[:250]
                ]
                st.dataframe(rows, width="stretch", hide_index=True)
