"""Corpora page: focused workspace creation, selection, and optional maintenance."""

from __future__ import annotations

import streamlit as st

from src.ui.services.corpus_manager import (
    clear_answer_cache,
    create_corpus,
    discover_corpora,
    list_source_pdfs,
    resolve_corpus_paths,
)
from src.ui.services.session_service import clear_chat_history, set_active_corpus_id
from src.ui.ui_kit import (
    callout,
    empty_banner,
    format_bytes,
    get_active_corpus,
    get_workspace_dirs,
    hairline_list,
    metric_row,
    page_header,
    section_heading,
    status_dot_html,
)


def render() -> None:
    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpora = discover_corpora(corpora_dir, include_legacy=True, legacy_dir=legacy_dir)
    corpus = get_active_corpus()

    page_header(
        "Corpora",
        "Create and switch between isolated document workspaces.",
        meta=corpus["display_name"] if corpus else None,
    )

    col_create, col_list = st.columns([1, 1.45])
    with col_create:
        section_heading("New workspace")
        with st.form("create_corpus_form", clear_on_submit=True):
            new_name = st.text_input(
                "Corpus Identifier",
                placeholder="e.g. propulsion_manuals_v1",
                help="Alphanumeric, dots, underscores, or hyphens.",
            )
            if st.form_submit_button("Create Corpus", type="primary", width="stretch"):
                try:
                    paths = create_corpus(new_name, corpora_dir)
                    set_active_corpus_id(paths.root.name)
                    st.success(f"Created workspace '{paths.root.name}'.")
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

    with col_list:
        section_heading("Workspaces", caption="Select active workspace from sidebar")
        if corpora:
            st.dataframe(
                [
                    {
                        "Active": "●" if corpus and item["name"] == corpus["name"] else "",
                        "Workspace": item["display_name"],
                        "Type": "Legacy" if item["is_legacy"] else "Isolated",
                        "Docs": item.get("document_count") or 0,
                        "Chunks": item.get("chunk_count") or 0,
                        "Status": "Ready" if (item["has_vector_index"] and item["has_graph"]) else "Setup",
                    }
                    for item in corpora
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            empty_banner("No workspaces", "Create a workspace to begin.")

    if corpus is None:
        return

    paths = resolve_corpus_paths(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
    total_bytes = sum(corpus.get("artifact_sizes", {}).values())
    pdfs = list_source_pdfs(corpus["name"], corpora_dir, legacy_dir=legacy_dir)

    if corpus["is_legacy"]:
        callout(
            "Legacy SR-71 is a protected historical baseline. Uploads and re-ingestion are disabled.",
            tone="warning",
        )

    metric_row([
        (len(pdfs), "Staged PDFs"),
        (corpus.get("document_count") or 0, "Ingested documents"),
        (corpus.get("chunk_count") or 0, "Text chunks"),
        (format_bytes(total_bytes), f"{len(corpus.get('artifact_sizes', {}))} files"),
    ])

    with st.expander("Workspace details, files & maintenance", expanded=False):
        section_heading("Artifacts")
        hairline_list([
            ("chunks.json", status_dot_html("Present" if corpus["has_chunks"] else "Missing", "success" if corpus["has_chunks"] else "warning")),
            ("vector_index.json", status_dot_html("Present" if corpus["has_vector_index"] else "Missing", "success" if corpus["has_vector_index"] else "warning")),
            ("knowledge_graph.json", status_dot_html("Present" if corpus["has_graph"] else "Missing", "success" if corpus["has_graph"] else "warning")),
            ("answer_cache.json", status_dot_html("Present" if corpus.get("has_answer_cache") else "Empty", "dark" if corpus.get("has_answer_cache") else "neutral")),
            ("Storage path", str(paths.root)),
        ])

        artifact_rows = [
            {"File": fname, "Size": format_bytes(size)}
            for fname, size in sorted(corpus.get("artifact_sizes", {}).items())
        ]
        if artifact_rows:
            section_heading("Stored files")
            st.dataframe(artifact_rows, width="stretch", hide_index=True)

        manifest = corpus.get("manifest")
        if manifest and isinstance(manifest.get("documents"), list):
            section_heading("Document manifest")
            st.dataframe(
                [
                    {
                        "Source": doc.get("source"),
                        "Pages": doc.get("pdf_page_count"),
                        "Chunks": doc.get("chunk_count"),
                        "OCR Used": doc.get("ocr_pages_used", "—"),
                    }
                    for doc in manifest["documents"]
                ],
                width="stretch",
                hide_index=True,
            )
        elif pdfs:
            section_heading("Staged PDFs")
            st.dataframe(
                [{"PDF": p.name, "Size": format_bytes(p.stat().st_size)} for p in pdfs],
                width="stretch",
                hide_index=True,
            )

        section_heading("Maintenance")
        c_cache, c_chat = st.columns(2)
        with c_cache:
            confirm_cache = st.checkbox(
                "Confirm deleting answer_cache.json for this corpus",
                key=f"confirm_clear_cache_{corpus['name']}",
            )
            if st.button(
                "Clear Per-Corpus Answer Cache",
                disabled=not confirm_cache or not corpus.get("has_answer_cache"),
                key=f"btn_clear_cache_{corpus['name']}",
                width="stretch",
            ):
                if clear_answer_cache(corpus["name"], corpora_dir, legacy_dir=legacy_dir):
                    st.success("Removed answer_cache.json.")
                    st.rerun()
        with c_chat:
            confirm_chat = st.checkbox(
                "Confirm clearing this session's chat history for this corpus",
                key=f"confirm_clear_chat_{corpus['name']}",
            )
            if st.button(
                "Clear Session Chat Thread",
                disabled=not confirm_chat,
                key=f"btn_clear_chat_{corpus['name']}",
                width="stretch",
            ):
                clear_chat_history(corpus["name"])
                st.success("Cleared session chat history.")
                st.rerun()
