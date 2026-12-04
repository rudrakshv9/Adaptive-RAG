
import json

import networkx as nx

import src.graph.builder as builder


def create_extraction_cache():
    """Create a small extraction cache for testing."""

    return {
        "chunk_1": {
            "fingerprint": "test_1",
            "result": {
                "status": "success",
                "chunk_id": "chunk_1",
                "source": "test.pdf",
                "page": 1,
                "entities": [
                    {
                        "name": "SR-71",
                        "type": "AIRCRAFT",
                        "description": "A reconnaissance aircraft."
                    },
                    {
                        "name": "SR-71 aircraft",
                        "type": "AIRCRAFT",
                        "description": "The SR-71 aircraft."
                    },
                    {
                        "name": "NASA",
                        "type": "ORGANIZATION",
                        "description": "Space agency."
                    }
                ],
                "relationships": [
                    {
                        "source": "SR-71",
                        "relation": "USED_BY",
                        "target": "NASA",
                        "description": "NASA used the aircraft."
                    },
                    {
                        "source": "SR-71",
                        "relation": "SAME_AS",
                        "target": "SR-71 aircraft",
                        "description": "Both names refer to the same aircraft."
                    },
                    {
                        "source": "Unknown Entity",
                        "relation": "RELATED_TO",
                        "target": "NASA",
                        "description": "This relationship has a missing source."
                    }
                ]
            }
        },
        "chunk_2": {
            "fingerprint": "test_2",
            "result": {
                "status": "success",
                "chunk_id": "chunk_2",
                "source": "test.pdf",
                "page": 2,
                "entities": [
                    {
                        "name": "NASA",
                        "type": "ORGANIZATION",
                        "description": "NASA organization."
                    }
                ],
                "relationships": [
                    {
                        "source": "SR-71",
                        "relation": "USED_BY",
                        "target": "NASA",
                        "description": "Additional evidence."
                    }
                ]
            }
        },
        "chunk_3": {
            "fingerprint": "test_3",
            "result": {
                "status": "failed",
                "chunk_id": "chunk_3"
            }
        }
    }


def build_test_graph():
    """Build a graph from the test fixture."""

    cache = create_extraction_cache()

    (
        graph,
        diagnostics,
        successful_chunks,
        failed_or_skipped_chunks,
    ) = builder.build_knowledge_graph(cache)

    return (
        graph,
        diagnostics,
        successful_chunks,
        failed_or_skipped_chunks,
    )


def test_duplicate_entities_are_merged():
    graph, diagnostics, _, _ = build_test_graph()

    # SR-71 and SR-71 aircraft should resolve to one node.
    assert "sr-71" in graph.nodes
    assert len(graph.nodes) == 2

    aliases = json.loads(graph.nodes["sr-71"]["aliases"])

    assert "SR-71" in aliases
    assert "SR-71 aircraft" in aliases


def test_relationship_evidence_is_aggregated():
    graph, diagnostics, _, _ = build_test_graph()

    edges = list(graph.edges(data=True))

    matching_edges = [
        edge for edge in edges
        if edge[2]["relation"] == "USED_BY"
    ]

    assert len(matching_edges) == 1

    evidence = json.loads(matching_edges[0][2]["evidence"])

    assert len(evidence) == 2

    chunk_ids = {item["chunk_id"] for item in evidence}

    assert chunk_ids == {"chunk_1", "chunk_2"}


def test_unmatched_relationship_is_reported():
    graph, diagnostics, _, _ = build_test_graph()

    unmatched = diagnostics["unmatched_relationships"]

    assert len(unmatched) == 1

    relationship = unmatched[0]

    assert relationship["source"] == "Unknown Entity"
    assert relationship["target"] == "NASA"
    assert relationship["relation"] == "RELATED_TO"
    assert relationship["reason"] == "Source entity is missing."


def test_failed_extractions_are_ignored():
    graph, diagnostics, successful, failed = build_test_graph()

    assert successful == 2
    assert failed == 1

    assert "chunk_3" not in [
        mention["chunk_id"]
        for _, attributes in graph.nodes(data=True)
        for mention in json.loads(attributes["mentions"])
    ]


def test_graph_contains_expected_entities():
    graph, diagnostics, _, _ = build_test_graph()

    assert "sr-71" in graph.nodes
    assert "nasa" in graph.nodes

    assert graph.number_of_nodes() == 2


def test_alias_relationships_are_collapsed():
    graph, diagnostics, _, _ = build_test_graph()

    collapsed = diagnostics["collapsed_alias_relationships"]

    assert len(collapsed) == 1
    assert collapsed[0]["relation"] == "SAME_AS"

    # No self-loop should be created by the alias relationship.
    assert not list(nx.selfloop_edges(graph))


def test_graph_export_files_are_valid(tmp_path, monkeypatch):
    (
        graph,
        diagnostics,
        successful_chunks,
        failed_or_skipped_chunks,
    ) = build_test_graph()

    json_path = tmp_path / "test_graph.json"
    graphml_path = tmp_path / "test_graph.graphml"

    # Redirect the builder's export paths to the temporary directory.
    monkeypatch.setattr(builder, "JSON_OUTPUT_PATH", json_path)
    monkeypatch.setattr(builder, "GRAPHML_OUTPUT_PATH", graphml_path)

    builder.export_graph(
        graph,
        diagnostics,
        successful_chunks,
        failed_or_skipped_chunks,
    )

    assert json_path.exists()
    assert graphml_path.exists()

    # Validate JSON export.
    with json_path.open("r", encoding="utf-8") as file:
        exported_data = json.load(file)

    assert exported_data["metadata"]["node_count"] == 2
    assert exported_data["metadata"]["successful_chunks"] == 2
    assert len(exported_data["nodes"]) == 2
    assert len(exported_data["edges"]) == 1

    # Validate GraphML export.
    exported_graph = nx.read_graphml(graphml_path)

    assert exported_graph.number_of_nodes() == 2
    assert exported_graph.number_of_edges() == 1


# ---------------------------------------------------------------------
# Entity correction tests
# ---------------------------------------------------------------------

def test_entity_corrections_are_loaded(tmp_path):
    corrections_path = tmp_path / "entity_corrections.json"

    corrections_data = {
        "chunk_1": [
            {
                "name": "Unknown Entity",
                "type": "CONCEPT",
                "description": "A manually verified entity."
            }
        ]
    }

    with corrections_path.open("w", encoding="utf-8") as file:
        json.dump(corrections_data, file)

    corrections = builder.load_entity_corrections(corrections_path)

    assert corrections == corrections_data


def test_missing_corrections_file_returns_empty_dict(tmp_path):
    corrections_path = tmp_path / "missing_corrections.json"

    corrections = builder.load_entity_corrections(corrections_path)

    assert corrections == {}


def test_entity_corrections_resolve_unmatched_relationships():
    cache = create_extraction_cache()

    corrections = {
        "chunk_1": [
            {
                "name": "Unknown Entity",
                "type": "CONCEPT",
                "description": "A manually verified entity."
            }
        ]
    }

    graph, diagnostics, successful, failed = (
        builder.build_knowledge_graph(cache, corrections)
    )

    # The corrected entity should now exist.
    assert "unknown entity" in graph.nodes

    # The previously unmatched relationship should now resolve.
    unmatched = diagnostics["unmatched_relationships"]

    assert len(unmatched) == 0

    # The relationship should exist in the graph.
    assert graph.has_edge("unknown entity", "nasa")

    assert successful == 2
    assert failed == 1


def test_corrected_entity_preserves_chunk_provenance():
    cache = create_extraction_cache()

    corrections = {
        "chunk_1": [
            {
                "name": "Unknown Entity",
                "type": "CONCEPT",
                "description": "A manually verified entity."
            }
        ]
    }

    graph, diagnostics, _, _ = builder.build_knowledge_graph(
        cache,
        corrections,
    )

    node = graph.nodes["unknown entity"]

    mentions = json.loads(node["mentions"])
    types = json.loads(node["types"])
    descriptions = json.loads(node["descriptions"])

    assert len(mentions) == 1
    assert mentions[0]["chunk_id"] == "chunk_1"
    assert mentions[0]["source"] == "test.pdf"
    assert mentions[0]["page"] == 1

    assert "CONCEPT" in types
    assert "A manually verified entity." in descriptions

def test_relationship_evidence_quote_is_preserved():
    quote = "The pump supplies fluid to the manifold."

    cache = {
        "chunk_1": {
            "fingerprint": "test_quote",
            "result": {
                "status": "success",
                "chunk_id": "chunk_1",
                "source": "test.pdf",
                "page": 1,
                "entities": [
                    {"name": "Pump", "type": "COMPONENT"},
                    {"name": "Manifold", "type": "COMPONENT"},
                ],
                "relationships": [
                    {
                        "source": "Pump",
                        "relation": "SUPPLIES",
                        "target": "Manifold",
                        "description": "The pump supplies the manifold.",
                        "evidence": quote,
                    }
                ],
            },
        }
    }

    graph, _, _, _ = builder.build_knowledge_graph(cache)

    edge_data = graph.get_edge_data("pump", "manifold")
    assert edge_data is not None
    assert "SUPPLIES" in edge_data

    evidence = json.loads(edge_data["SUPPLIES"]["evidence"])

    assert len(evidence) == 1
    assert evidence[0]["quote"] == quote
    assert evidence[0]["source"] == "test.pdf"
    assert evidence[0]["page"] == 1
    assert evidence[0]["chunk_id"] == "chunk_1"


def test_builder_import_does_not_configure_root_logging():
    import subprocess
    import sys

    script = (
        "import logging; "
        "import src.graph.builder; "
        "assert logging.getLogger().handlers == []"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_build_knowledge_graph_does_not_mutate_input_extractions():
    cache = create_extraction_cache()
    original_count = len(cache["chunk_1"]["result"]["entities"])
    corrections = {
        "chunk_1": [
            {
                "name": "Unknown Entity",
                "type": "CONCEPT",
                "description": "A manually verified entity.",
            }
        ]
    }

    builder.build_knowledge_graph(cache, corrections)
    builder.build_knowledge_graph(cache, corrections)

    assert len(cache["chunk_1"]["result"]["entities"]) == original_count


def test_build_knowledge_graph_filters_stale_chunks():
    cache = create_extraction_cache()

    graph, diagnostics, successful, failed = builder.build_knowledge_graph(
        cache,
        valid_chunk_ids={"chunk_1"},
    )

    assert successful == 1
    assert failed == 0
    assert diagnostics["stale_chunks"] == ["chunk_2", "chunk_3"]
    all_mentions = [
        mention["chunk_id"]
        for _, attrs in graph.nodes(data=True)
        for mention in json.loads(attrs["mentions"])
    ]
    assert "chunk_2" not in all_mentions
    assert "chunk_1" in all_mentions