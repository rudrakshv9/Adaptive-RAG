"""Document Ingestion page: streamlined PDF upload, execution, and collapsible diagnostics."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.ui.services.corpus_manager import (
    list_source_pdfs,
    read_corpus_json,
    resolve_corpus_paths,
    save_uploaded_pdfs,
)
from src.ui.services.job_manager import get_job_manager, submit_ingestion_job
from src.ui.services.session_service import get_session_id
from src.ui.services.settings_service import get_environment_status, get_settings
from src.ui.ui_kit import (
    callout,
    empty_banner,
    format_bytes,
    get_active_corpus,
    get_workspace_dirs,
    job_drawer,
    metric_row,
    page_header,
    section_heading,
)


def render() -> None:
    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpus = get_active_corpus()
    settings = get_settings()
    env_status = get_environment_status()

    if corpus is None:
        page_header("Document Ingestion", "Upload PDFs and chunk them for indexing.")
        empty_banner(
            "No workspace selected",
            "Create a workspace before uploading PDFs or running ingestion.",
            action_label="Open Corpora",
            target_page="Corpora",
            key="ingest_empty_corpora",
        )
        return

    paths = resolve_corpus_paths(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
    is_legacy = corpus["is_legacy"]
    source_pdfs = list_source_pdfs(corpus["name"], corpora_dir, legacy_dir=legacy_dir)

    page_header(
        "Document Ingestion",
        "Add PDF documents and process them into searchable text chunks.",
        meta=f"{corpus['display_name']} · {len(source_pdfs)} PDFs",
    )

    if is_legacy:
        callout(
            "Legacy SR-71 is a protected baseline. Switch to an isolated workspace to ingest new PDFs.",
            tone="warning",
        )
    else:
        section_heading("1. Add documents")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{corpus['name']}",
        )
        if uploaded_files and st.button(
            f"Save {len(uploaded_files)} PDF(s) to Workspace",
            type="primary",
            key=f"save_uploads_{corpus['name']}",
        ):
            try:
                saved = save_uploaded_pdfs(
                    corpus["name"],
                    [(item.name, item.getvalue()) for item in uploaded_files],
                    corpora_dir,
                )
                st.success(f"Saved {len(saved)} file(s).")
                st.rerun()
            except ValueError as error:
                st.error(str(error))

        if source_pdfs:
            st.caption(
                "Staged PDFs: " + ", ".join(f"{p.name} ({format_bytes(p.stat().st_size)})" for p in source_pdfs[:8])
                + (f" (+{len(source_pdfs) - 8} more)" if len(source_pdfs) > 8 else "")
            )
        elif corpus.get("document_count"):
            st.caption(f"{corpus['document_count']} document(s) already ingested.")
        else:
            st.caption("Upload PDFs above or set a local PDF directory under Advanced options.")

        section_heading("2. Run ingestion")
        with st.form(f"ingest_form_{corpus['name']}"):
            needs_confirm = corpus["has_chunks"]
            confirm_overwrite = True
            if needs_confirm:
                confirm_overwrite = st.checkbox(
                    "Confirm overwriting existing chunks.json",
                    value=False,
                )

            with st.expander("Advanced ingestion options (chunking, OCR & input path)", expanded=False):
                r1c1, r1c2 = st.columns(2)
                with r1c1:
                    chunk_size = st.number_input("Chunk Size (words)", min_value=50, max_value=4000, value=int(settings.default_chunk_size))
                    ocr_fallback = st.checkbox("Enable Tesseract OCR fallback", value=False)
                    quality_report_only = st.checkbox("Quality report only (leave chunks unchanged)", value=False)
                with r1c2:
                    overlap = st.number_input("Overlap (words)", min_value=0, max_value=2000, value=int(settings.default_overlap))
                    ocr_dpi = st.number_input("OCR DPI", min_value=72, max_value=600, value=int(settings.ocr_dpi))

                custom_input_dir = st.text_input(
                    "Input Path",
                    value=str(paths.documents) if source_pdfs else "",
                    placeholder=str(paths.documents),
                    key=f"ingest_input_dir_{corpus['name']}",
                )
                if ocr_fallback and not env_status["tesseract_available"]:
                    st.warning("Tesseract was not detected; sparse pages will be flagged engine_unavailable.")

            if st.form_submit_button("Start Ingestion Job", type="primary"):
                if needs_confirm and not quality_report_only and not confirm_overwrite:
                    st.error("Confirm overwriting existing chunks.json before running ingestion.")
                else:
                    target_input = Path(custom_input_dir.strip()) if custom_input_dir.strip() else paths.documents
                    if not target_input.exists():
                        st.error(f"Input path does not exist: {target_input}")
                    elif overlap >= chunk_size:
                        st.error("Overlap must be smaller than chunk size.")
                    else:
                        try:
                            job_id = submit_ingestion_job(
                                get_job_manager(),
                                owner_session_id=get_session_id(),
                                corpus_id=corpus["name"],
                                input_path=target_input,
                                chunk_size=int(chunk_size),
                                overlap=int(overlap),
                                ocr_fallback=bool(ocr_fallback),
                                quality_report_only=bool(quality_report_only),
                                ocr_dpi=int(ocr_dpi),
                                corpora_dir=corpora_dir,
                            )
                            st.success(f"Submitted ingestion job {job_id}.")
                            st.rerun()
                        except ValueError as error:
                            st.error(str(error))

    job_drawer(
        corpus_id=corpus["name"],
        job_types={"ingestion", "quality_report"},
        key_prefix=f"ingest_jobs_{corpus['name']}",
        heading="Ingestion progress",
    )

    quality_report = read_corpus_json(paths.page_quality_report)
    if isinstance(quality_report, dict) and isinstance(quality_report.get("summary"), dict):
        summary = quality_report["summary"]
        with st.expander("Document inspection & page quality report", expanded=False):
            metric_row([
                (quality_report.get("page_count", 0), "Total pages"),
                (summary.get("ok_pages", 0), "OK pages"),
                (summary.get("low_text_pages", 0), "Low text"),
                (summary.get("ocr_pages_used", 0), "OCR used"),
            ])
            only_flagged = st.checkbox("Show only pages needing review (quality != ok)", value=False, key=f"quality_flagged_{corpus['name']}")
            rows = []
            for doc in quality_report.get("documents", []):
                for page in doc.get("pages", []):
                    if only_flagged and page.get("quality") == "ok":
                        continue
                    rows.append({
                        "Source": doc.get("source"),
                        "Page": page.get("page"),
                        "Quality": page.get("quality"),
                        "Method": page.get("extraction_method"),
                        "Words": page.get("word_count"),
                        "OCR": page.get("ocr_status"),
                    })
            if rows:
                st.dataframe(rows, width="stretch", hide_index=True)
            else:
                st.caption("All pages passed quality checks.")
