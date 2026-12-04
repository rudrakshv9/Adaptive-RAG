"""Knowledge Graph page: spacious interactive explorer with contextual entity details."""

from __future__ import annotations

import streamlit as st

from src.ui.graph_canvas import build_subgraph_payload, render_graph_canvas
from src.ui.services.corpus_manager import read_corpus_json, resolve_corpus_paths
from src.ui.ui_kit import (
    empty_banner,
    get_active_corpus,
    get_workspace_dirs,
    hairline_list,
    page_header,
    section_heading,
)


def _dot_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def _build_neighborhood_dot(
    focus_id: str,
    nodes_by_id: dict[str, dict],
    edges: list[dict],
    max_edges: int = 25,
) -> str:
    """Retained utility for DOT serialization of a node neighborhood."""
    incident = [
        edge for edge in edges
        if edge.get("source") == focus_id or edge.get("target") == focus_id
    ][:max_edges]

    visible_node_ids = {focus_id}
    for edge in incident:
        if edge.get("source"):
            visible_node_ids.add(edge["source"])
        if edge.get("target"):
            visible_node_ids.add(edge["target"])

    lines = ["digraph KnowledgeGraph {"]
    for nid in sorted(visible_node_ids):
        label = nodes_by_id.get(nid, {}).get("name", nid)
        lines.append(f'  "{_dot_escape(nid)}" [label="{_dot_escape(label)}"];')
    for edge in incident:
        lines.append(
            f'  "{_dot_escape(edge.get("source", ""))}" -> "{_dot_escape(edge.get("target", ""))}" '
            f'[label="{_dot_escape(edge.get("relation", ""))}"];'
        )
    lines.append("}")
    return "\n".join(lines)


def render() -> None:
    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpus = get_active_corpus()

    if corpus is None:
        page_header("Knowledge Graph", "Explore entities, directed relationships, and source evidence.")
        empty_banner("No workspace selected", "Create or select a workspace first.", action_label="Open Corpora", target_page="Corpora")
        return

    paths = resolve_corpus_paths(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
    graph_data = read_corpus_json(paths.knowledge_graph)
    if not isinstance(graph_data, dict):
        page_header("Knowledge Graph", "Explore entities, directed relationships, and source evidence.", meta=corpus["display_name"])
        empty_banner(
            "Knowledge graph not built",
            "Run Graph Extraction and build knowledge_graph.json to explore entities and relationships.",
            action_label="Open Graph Extraction",
            target_page="Graph Extraction",
            key="kg_goto_extract",
        )
        return

    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])
    meta = graph_data.get("metadata", {})
    diagnostics = graph_data.get("diagnostics", {})

    nodes_by_id = {n["id"]: n for n in nodes if isinstance(n, dict) and "id" in n}
    degrees: dict[str, int] = {nid: 0 for nid in nodes_by_id}
    for edge in edges:
        if edge.get("source") in degrees:
            degrees[edge["source"]] += 1
        if edge.get("target") in degrees:
            degrees[edge["target"]] += 1

    page_header(
        "Knowledge Graph",
        "Inspect entity neighborhoods, relationships, and document provenance.",
        meta=f"{meta.get('node_count', len(nodes))} entities · {meta.get('edge_count', len(edges))} edges",
    )

    all_types = sorted({t for n in nodes for t in n.get("types", []) if isinstance(t, str)})
    all_relations = sorted({e.get("relation", "") for e in edges if e.get("relation")})

    query = st.text_input(
        "Search entities or relationships",
        placeholder="Filter by entity name, alias, description, or relation...",
        key=f"kg_search_{corpus['name']}",
    ).strip().casefold()

    with st.expander("Type & relationship filters", expanded=False):
        f2, f3 = st.columns(2)
        with f2:
            selected_types = st.multiselect("Entity Types", options=all_types, key=f"kg_types_{corpus['name']}")
        with f3:
            selected_relations = st.multiselect("Relation Labels", options=all_relations, key=f"kg_rels_{corpus['name']}")

    filtered_nodes = []
    for node in nodes:
        if selected_types and not (set(selected_types) & set(node.get("types", []))):
            continue
        if query:
            haystack = " ".join([
                node.get("id", ""),
                node.get("name", ""),
                *node.get("aliases", []),
                *node.get("descriptions", []),
            ]).casefold()
            if query not in haystack:
                continue
        filtered_nodes.append(node)

    filtered_node_ids = {n["id"] for n in filtered_nodes}
    filtered_edges = []
    for edge in edges:
        if selected_relations and edge.get("relation") not in selected_relations:
            continue
        if query:
            edge_haystack = " ".join([
                edge.get("source", ""),
                edge.get("relation", ""),
                edge.get("target", ""),
                *edge.get("descriptions", []),
            ]).casefold()
            if (
                query not in edge_haystack
                and edge.get("source") not in filtered_node_ids
                and edge.get("target") not in filtered_node_ids
            ):
                continue
        elif selected_types and (
            edge.get("source") not in filtered_node_ids
            and edge.get("target") not in filtered_node_ids
        ):
            continue
        filtered_edges.append(edge)

    tab_explore, tab_entities, tab_edges, tab_diag = st.tabs([
        "Explorer",
        f"Entities ({len(filtered_nodes)})",
        f"Relationships ({len(filtered_edges)})",
        "Diagnostics",
    ])

    with tab_explore:
        if not filtered_nodes:
            empty_banner("No matching entities", "Clear or broaden the search and type filters above.")
        else:
            sorted_candidates = sorted(
                filtered_nodes,
                key=lambda item: (-degrees.get(item["id"], 0), item.get("name", "")),
            )
            candidate_ids = [item["id"] for item in sorted_candidates]
            focus_state_key = f"kg_focus_{corpus['name']}"
            if st.session_state.get(focus_state_key) not in candidate_ids:
                st.session_state[focus_state_key] = candidate_ids[0]

            c_pick, c_hops, c_cap = st.columns([2.4, 0.8, 1], vertical_alignment="top")
            with c_pick:
                focus_id = st.selectbox(
                    "Focus Entity",
                    options=candidate_ids,
                    format_func=lambda nid: f"{nodes_by_id[nid].get('name', nid)} ({degrees.get(nid, 0)} edges)",
                    key=focus_state_key,
                )
            with c_hops:
                hops = st.radio("Depth", options=[1, 2], horizontal=True, key=f"kg_hops_{corpus['name']}")
            with c_cap:
                max_edges = st.slider("Max Edges", min_value=5, max_value=80, value=30, key=f"kg_max_edges_{corpus['name']}")

            col_canvas, col_inspector = st.columns([1.85, 1.1])
            with col_canvas:
                graph_edges_pool = filtered_edges if (selected_relations or query) else edges
                payload = build_subgraph_payload(
                    focus_id,
                    nodes_by_id,
                    graph_edges_pool,
                    hops=int(hops),
                    max_edges=int(max_edges),
                )
                if not payload["edges"] and len(payload["nodes"]) <= 1:
                    st.caption("Selected entity has no matching edges under current filters.")
                render_graph_canvas(payload, height=500)

            with col_inspector:
                focus_node = nodes_by_id.get(focus_id, {})
                st.subheader(focus_node.get("name", focus_id))
                hairline_list([
                    ("Type", ", ".join(focus_node.get("types", [])) or "—"),
                    ("Aliases", ", ".join(focus_node.get("aliases", [])) or "—"),
                    ("Mentions", str(len(focus_node.get("mentions", [])))),
                    ("Connections", str(degrees.get(focus_id, 0))),
                ])

                descriptions = focus_node.get("descriptions", [])
                if descriptions:
                    with st.expander(f"Descriptions ({len(descriptions)})", expanded=False):
                        for desc in descriptions[:8]:
                            st.markdown(f"- {desc}")

                incident_edges = [
                    edge for edge in edges
                    if edge.get("source") == focus_id or edge.get("target") == focus_id
                ]
                with st.expander(f"Connected relationships ({len(incident_edges)})", expanded=False):
                    neighbors: list[str] = []
                    for edge in incident_edges[:15]:
                        src = edge["source"]
                        tgt = edge["target"]
                        other = tgt if src == focus_id else src
                        if other in nodes_by_id and other not in neighbors:
                            neighbors.append(other)
                        src_name = nodes_by_id.get(src, {}).get("name", src)
                        tgt_name = nodes_by_id.get(tgt, {}).get("name", tgt)
                        st.markdown(f"**{src_name}** — `{edge['relation']}` → **{tgt_name}**")
                        for ev in edge.get("evidence", []):
                            st.caption(f"{ev.get('source')} · p. {ev.get('page')}")
                            if ev.get("quote"):
                                st.markdown(f"> {ev['quote']}")

                    if neighbors:
                        st.caption("Jump to connected entity:")
                        jump_cols = st.columns(2)
                        for idx, nid in enumerate(neighbors[:6]):
                            with jump_cols[idx % 2]:
                                if nid in candidate_ids and st.button(
                                    nodes_by_id[nid].get("name", nid)[:24],
                                    key=f"kg_jump_{corpus['name']}_{nid}_{idx}",
                                    width="stretch",
                                ):
                                    st.session_state[focus_state_key] = nid
                                    st.rerun()

    with tab_entities:
        if filtered_nodes:
            st.dataframe(
                [
                    {
                        "Name": n.get("name"),
                        "Type": ", ".join(n.get("types", [])),
                        "Aliases": len(n.get("aliases", [])),
                        "Mentions": len(n.get("mentions", [])),
                        "Degree": degrees.get(n["id"], 0),
                    }
                    for n in filtered_nodes
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            empty_banner("No entities matched", "Adjust your search or entity type filters.")

    with tab_edges:
        if filtered_edges:
            st.dataframe(
                [
                    {
                        "Source": nodes_by_id.get(e["source"], {}).get("name", e["source"]),
                        "Relation": e.get("relation"),
                        "Target": nodes_by_id.get(e["target"], {}).get("name", e["target"]),
                        "Evidence": len(e.get("evidence", [])),
                        "Sample Quote": (e.get("evidence") or [{}])[0].get("quote", ""),
                    }
                    for e in filtered_edges
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            empty_banner("No relationships matched", "Adjust your search or relation filters.")

    with tab_diag:
        hairline_list([
            ("Source chunks", str(meta.get("successful_chunks", "—"))),
            ("Malformed entities", str(len(diagnostics.get("malformed_entities", [])))),
            ("Malformed relationships", str(len(diagnostics.get("malformed_relationships", [])))),
            ("Unmatched relationships", str(len(diagnostics.get("unmatched_relationships", [])))),
            ("Collapsed alias edges", str(len(diagnostics.get("collapsed_alias_relationships", [])))),
            ("Stale chunks skipped", str(len(diagnostics.get("stale_chunks", [])))),
        ])
        unmatched = diagnostics.get("unmatched_relationships", [])
        if unmatched:
            section_heading("Unmatched relationships")
            st.dataframe(
                [
                    {
                        "Source": u.get("source"),
                        "Relation": u.get("relation"),
                        "Target": u.get("target"),
                        "Chunk ID": (u.get("provenance") or {}).get("chunk_id"),
                        "Reason": u.get("reason"),
                    }
                    for u in unmatched
                ],
                width="stretch",
                hide_index=True,
            )
