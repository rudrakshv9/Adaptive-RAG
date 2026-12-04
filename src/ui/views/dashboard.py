"""Dashboard page: calm overview of the active corpus and clear next step."""

from __future__ import annotations

import streamlit as st

from src.ui.services.corpus_manager import (
    discover_corpora,
    read_corpus_json,
    resolve_corpus_paths,
)
from src.ui.services.evaluation_manager import (
    discover_corpus_evaluation_results,
    discover_evaluation_results,
    summarize_evaluation_result,
)
from src.ui.ui_kit import (
    empty_banner,
    get_active_corpus,
    get_workspace_dirs,
    hairline_list,
    job_drawer,
    metric_row,
    page_header,
    section_heading,
    status_dot_html,
)


def render() -> None:
    corpora_dir, legacy_dir, evaluation_dir = get_workspace_dirs()
    corpora = discover_corpora(corpora_dir, include_legacy=True, legacy_dir=legacy_dir)
    corpus = get_active_corpus()

    if corpus is None:
        page_header("Dashboard", "Overview of your active workspace and next workflow step.")
        empty_banner(
            "Welcome to Adaptive RAG",
            "No workspaces found. Create a workspace and upload PDF documents to build your vector index and knowledge graph.",
            action_label="Create Workspace",
            target_page="Corpora",
            key="dash_empty_corpora",
        )
        return

    paths = resolve_corpus_paths(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
    is_ready = corpus["has_chunks"] and corpus["has_vector_index"] and corpus["has_graph"]

    chunks = read_corpus_json(paths.chunks)
    chunk_count = len(chunks) if isinstance(chunks, list) else (corpus.get("chunk_count") or 0)
    doc_count = corpus.get("document_count") or 0

    vi_data = read_corpus_json(paths.vector_index)
    indexed_count = len(vi_data.get("entries", {})) if isinstance(vi_data, dict) else 0

    kg_data = read_corpus_json(paths.knowledge_graph)
    kg_meta = kg_data.get("metadata", {}) if isinstance(kg_data, dict) else {}
    kg_nodes = kg_meta.get("node_count", len(kg_data.get("nodes", [])) if isinstance(kg_data, dict) else 0)
    kg_edges = kg_meta.get("edge_count", len(kg_data.get("edges", [])) if isinstance(kg_data, dict) else 0)

    page_header(
        "Dashboard",
        "Overview of your active workspace and recommended next action.",
        meta=corpus["display_name"],
    )

    metric_row([
        (doc_count, "Documents"),
        (chunk_count, "Text chunks"),
        (f"{indexed_count}/{chunk_count}" if chunk_count else indexed_count, "Vector index"),
        (f"{kg_nodes} nodes" if corpus["has_graph"] else "Not built", "Knowledge graph"),
    ])

    # Single clear next step
    if not corpus["has_chunks"] and not corpus["is_legacy"]:
        next_label, next_page, hint = ("Ingest Documents", "Document Ingestion", "Upload and chunk PDF documents to begin.")
    elif corpus["has_chunks"] and not corpus["has_vector_index"]:
        next_label, next_page, hint = ("Build Vector Index", "Vector Index", "Generate embeddings for semantic retrieval.")
    elif corpus["has_chunks"] and not corpus.get("has_extractions"):
        next_label, next_page, hint = ("Extract Knowledge Graph", "Graph Extraction", "Extract entities and relationships from chunks.")
    elif corpus.get("has_extractions") and not corpus["has_graph"]:
        next_label, next_page, hint = ("Build Knowledge Graph", "Graph Extraction", "Construct the graph from extracted entities.")
    else:
        next_label, next_page, hint = ("Open Chat", "Chat", "Workspace is ready for grounded question answering.")

    c_cta, c_note = st.columns([1.2, 2.8], vertical_alignment="center")
    with c_cta:
        if st.button(next_label, key="dash_primary_next", type="primary", width="stretch"):
            st.session_state["active_page"] = next_page
            st.rerun()
    with c_note:
        state_html = status_dot_html("Ready" if is_ready else "Setup incomplete", "success" if is_ready else "warning")
        st.markdown(f"{state_html} &nbsp; <span class='ol-mono'>{hint}</span>", unsafe_allow_html=True)

    job_drawer(key_prefix="dashboard_jobs", heading="Recent activity")

    with st.expander("Workspace details & evaluation history", expanded=False):
        section_heading("Pipeline artifacts")
        hairline_list([
            ("Workspace type", "Legacy baseline" if corpus["is_legacy"] else "Isolated workspace"),
            ("Chunks", status_dot_html("Ready" if corpus["has_chunks"] else "Missing", "success" if corpus["has_chunks"] else "warning")),
            ("Vector index", status_dot_html(f"{indexed_count} vectors" if corpus["has_vector_index"] else "Missing", "success" if corpus["has_vector_index"] else "warning")),
            ("Knowledge graph", status_dot_html(f"{kg_nodes} nodes · {kg_edges} edges" if corpus["has_graph"] else "Missing", "success" if corpus["has_graph"] else "warning")),
            ("Directory", str(paths.root)),
        ])

        section_heading("All workspaces", caption=f"{len(corpora)} available")
        st.dataframe(
            [
                {
                    "Workspace": item["display_name"],
                    "Type": "Legacy" if item["is_legacy"] else "Isolated",
                    "Documents": item.get("document_count") or 0,
                    "Chunks": item.get("chunk_count") or 0,
                    "Ready": "Yes" if (item["has_chunks"] and item["has_vector_index"] and item["has_graph"]) else "No",
                }
                for item in corpora
            ],
            width="stretch",
            hide_index=True,
        )

        results = discover_evaluation_results(evaluation_dir) + discover_corpus_evaluation_results(corpora_dir)
        results.sort(key=lambda item: item.get("modified", 0), reverse=True)
        eval_rows = []
        for entry in results[:8]:
            parsed = summarize_evaluation_result(entry["path"])
            if not parsed:
                continue
            if parsed["kind"] == "rag_evaluation":
                m = parsed.get("summary", {})
                k = parsed.get("top_k", 8)
                hit = m.get(f"retrieval_hit_rate_at_{k}")
                rec = m.get(f"mean_relevant_chunk_recall_at_{k}")
                eval_rows.append({
                    "Report": parsed["name"],
                    "Set": parsed["set_id"],
                    "Hit Rate": f"{hit:.1%}" if isinstance(hit, (int, float)) else "—",
                    "Recall": f"{rec:.1%}" if isinstance(rec, (int, float)) else "—",
                })
            elif parsed["kind"] == "retrieval_benchmark":
                a = parsed.get("adaptive_metrics", {})
                eval_rows.append({
                    "Report": parsed["name"],
                    "Set": parsed["set_id"],
                    "Hit Rate": f"{a['hit_rate@3']:.1%}" if isinstance(a.get("hit_rate@3"), (int, float)) else "—",
                    "Recall": f"{a['recall@3']:.1%}" if isinstance(a.get("recall@3"), (int, float)) else "—",
                })
        if eval_rows:
            section_heading("Recent evaluations")
            st.dataframe(eval_rows, width="stretch", hide_index=True)
