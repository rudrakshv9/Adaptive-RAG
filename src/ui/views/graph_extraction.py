"""Graph Extraction page: sequential extraction -> graph build workflow with collapsible details."""

from __future__ import annotations

import json
import os
from dataclasses import replace

import streamlit as st

from src.graph.extractor import get_chunk_fingerprint
from src.ingestion.document_structure import prepare_graph_extraction_chunks
from src.ui.services.connectivity_service import get_connectivity_status
from src.ui.services.corpus_manager import (
    read_corpus_json,
    resolve_corpus_paths,
    resolve_extractions_path,
)
from src.ui.services.job_manager import (
    get_job_manager,
    submit_graph_build_job,
    submit_graph_extraction_job,
)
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
    section_heading,
)


def _save_entity_corrections(path, corrections: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(corrections, indent=4, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def render() -> None:
    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpus = get_active_corpus()
    settings = get_settings()
    env_status = get_environment_status()

    if corpus is None:
        page_header("Graph Extraction", "Extract entities and relationships to build the knowledge graph.")
        empty_banner("No workspace selected", "Create or select a workspace first.", action_label="Open Corpora", target_page="Corpora")
        return

    paths = resolve_corpus_paths(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
    extractions_path = resolve_extractions_path(paths)
    source_chunks = read_corpus_json(paths.chunks)
    if not isinstance(source_chunks, list) or not source_chunks:
        page_header("Graph Extraction", "Extract entities and relationships to build the knowledge graph.", meta=corpus["display_name"])
        empty_banner(
            "No source chunks available",
            "Run Document Ingestion to create chunks before extracting graph evidence.",
            action_label="Open Document Ingestion",
            target_page="Document Ingestion",
            key="ext_goto_ingest",
        )
        return

    prepared_chunks = prepare_graph_extraction_chunks(source_chunks)
    cache_data = read_corpus_json(extractions_path)
    results = cache_data.get("results", {}) if isinstance(cache_data, dict) else {}
    if not isinstance(results, dict):
        results = {}

    cached_valid = 0
    failed_count = 0
    pending_count = 0
    chunk_rows = []
    for chunk in prepared_chunks:
        cid = chunk["chunk_id"]
        fp = get_chunk_fingerprint(chunk, settings.generation_model)
        entry = results.get(cid)
        res = entry.get("result", {}) if isinstance(entry, dict) else {}
        status = res.get("status") if isinstance(res, dict) else None
        if isinstance(entry, dict) and entry.get("fingerprint") == fp and status == "success":
            state = "cached"
            cached_valid += 1
        elif status == "success":
            state = "stale_fingerprint"
            pending_count += 1
        elif status == "failed":
            state = "failed"
            failed_count += 1
            pending_count += 1
        else:
            state = "pending"
            pending_count += 1

        chunk_rows.append({
            "Chunk ID": cid,
            "Source": chunk.get("source"),
            "Page": chunk.get("page"),
            "State": state,
            "Entities": len(res.get("entities", [])) if isinstance(res, dict) else 0,
            "Relations": len(res.get("relationships", [])) if isinstance(res, dict) else 0,
            "Error": res.get("error", "") if isinstance(res, dict) else "",
        })

    corrections = read_corpus_json(paths.entity_corrections)
    if not isinstance(corrections, dict):
        corrections = {}

    page_header(
        "Graph Extraction",
        "Extract entities and relationships from text chunks, then build the knowledge graph.",
        meta=corpus["display_name"],
    )

    metrics = [
        (len(prepared_chunks), "Prepared chunks"),
        (cached_valid, "Cached extractions"),
        (pending_count, "Pending extraction"),
    ]
    if failed_count > 0:
        metrics.append((failed_count, "Failed"))
    metric_row(metrics)

    conn = get_connectivity_status() if pending_count > 0 else None
    if pending_count > 0 and not env_status["api_key_configured"]:
        callout("Gemini API key is missing. Configure credentials in Settings before extracting pending chunks.", tone="error")
    elif pending_count > 0 and conn is not None and not conn.can_use_gemini:
        callout(f"{conn.label} — {conn.message}", tone="warning" if conn.state == "offline" else "error")

    section_heading("1. Extract entities & relations")
    with st.form(f"extract_form_{corpus['name']}"):
        confirm_ext = True
        if corpus["is_legacy"]:
            confirm_ext = st.checkbox(
                "Confirm running extraction on Legacy SR-71",
                value=False,
            )

        with st.expander("Advanced extraction options", expanded=False):
            model_name = st.text_input("Extraction Model", value=settings.generation_model)
            c2, c3 = st.columns(2)
            with c2:
                group_size = st.number_input("Chunks / Request", min_value=1, max_value=4, value=int(settings.default_group_size))
            with c3:
                max_attempts = st.number_input("Max Attempts", min_value=1, max_value=10, value=int(settings.default_max_attempts))

        offline_blocked = pending_count > 0 and conn is not None and not conn.can_use_gemini
        ext_disabled = (pending_count > 0 and not env_status["api_key_configured"]) or offline_blocked
        if st.form_submit_button("Start Graph Extraction", type="primary", disabled=ext_disabled):
            if offline_blocked and conn is not None:
                st.error(conn.message)
            elif not confirm_ext:
                st.error("Please confirm before running extraction on Legacy SR-71.")
            elif not model_name.strip():
                st.error("Model name cannot be empty.")
            else:
                try:
                    run_settings = replace(settings, generation_model=model_name.strip())
                    job_id = submit_graph_extraction_job(
                        get_job_manager(),
                        owner_session_id=get_session_id(),
                        corpus_id=corpus["name"],
                        settings=run_settings,
                        group_size=int(group_size),
                        max_attempts=int(max_attempts),
                        corpora_dir=corpora_dir,
                        legacy_dir=legacy_dir,
                    )
                    st.success(f"Submitted extraction job {job_id}.")
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

    section_heading("2. Build knowledge graph")
    with st.form(f"build_graph_form_{corpus['name']}"):
        confirm_rebuild = True
        if corpus["has_graph"]:
            confirm_rebuild = st.checkbox("Confirm rebuilding knowledge_graph.json and .graphml", value=False)
        else:
            st.caption("Builds the canonical NetworkX graph from cached extractions.")

        if st.form_submit_button(
            "Build / Rebuild Knowledge Graph",
            type="secondary" if pending_count > 0 else "primary",
            disabled=not extractions_path.is_file(),
        ):
            if not confirm_rebuild:
                st.error("Confirm rebuilding the existing knowledge graph first.")
            else:
                try:
                    job_id = submit_graph_build_job(
                        get_job_manager(),
                        owner_session_id=get_session_id(),
                        corpus_id=corpus["name"],
                        corpora_dir=corpora_dir,
                        legacy_dir=legacy_dir,
                    )
                    st.success(f"Submitted graph build job {job_id}.")
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))

    job_drawer(
        corpus_id=corpus["name"],
        job_types={"graph_extraction", "graph_build"},
        key_prefix=f"extract_jobs_{corpus['name']}",
        heading="Extraction & build progress",
    )

    with st.expander("Chunk coverage, diagnostics & entity corrections", expanded=False):
        hairline_list([
            ("Extraction cache", extractions_path.name if extractions_path.is_file() else "Missing"),
            ("Excluded noise/ref chunks", str(len(source_chunks) - len(prepared_chunks))),
            ("Cached entries", str(len(results))),
            ("Corrections chunks", str(len(corrections))),
        ])

        tab_chunks, tab_corrections = st.tabs(["Chunk Coverage & Failures", "Entity Corrections"])
        with tab_chunks:
            filter_state = st.selectbox(
                "Filter Chunk State",
                options=["all", "failed", "pending", "stale_fingerprint", "cached"],
                key=f"ext_filter_{corpus['name']}",
            )
            filtered = [r for r in chunk_rows if filter_state == "all" or r["State"] == filter_state]
            if filtered:
                st.dataframe(filtered, width="stretch", hide_index=True)
            else:
                empty_banner("No matching chunks", "Try selecting a different chunk state filter.")

        with tab_corrections:
            if corrections:
                corr_rows = [
                    {
                        "Chunk ID": cid,
                        "Name": item.get("name"),
                        "Type": item.get("type"),
                        "Description": item.get("description", ""),
                    }
                    for cid, items in corrections.items()
                    if isinstance(items, list)
                    for item in items
                    if isinstance(item, dict)
                ]
                st.dataframe(corr_rows, width="stretch", hide_index=True)

            with st.form(f"add_correction_form_{corpus['name']}"):
                c1, c2, c3 = st.columns([1.4, 1.2, 0.8])
                with c1:
                    target_chunk_id = st.selectbox("Chunk ID", options=[c["chunk_id"] for c in source_chunks])
                with c2:
                    entity_name = st.text_input("Entity Name", placeholder="e.g. oxidizer")
                with c3:
                    entity_type = st.text_input("Entity Type", value="CONCEPT")
                entity_desc = st.text_input("Description", placeholder="Short verified description from source text")
                confirm_corr = st.checkbox("Confirm saving entity correction", value=False)
                if st.form_submit_button("Add Entity Correction"):
                    if not confirm_corr:
                        st.error("Confirm saving entity correction first.")
                    elif not entity_name.strip():
                        st.error("Entity name is required.")
                    else:
                        updated = dict(corrections)
                        chunk_list = list(updated.get(target_chunk_id, []))
                        chunk_list.append({
                            "name": entity_name.strip(),
                            "type": entity_type.strip() or "OTHER",
                            "description": entity_desc.strip(),
                        })
                        updated[target_chunk_id] = chunk_list
                        _save_entity_corrections(paths.entity_corrections, updated)
                        st.success(f"Saved correction for {target_chunk_id}. Rebuild the knowledge graph to apply it.")
                        st.rerun()
