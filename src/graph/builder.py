
import argparse
import json
import logging
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import networkx as nx


# ---------------------------------------------------------------------
# Paths and logging
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXTRACTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "extractions.json"
ENTITY_CORRECTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "entity_corrections.json"
)
JSON_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_graph.json"
GRAPHML_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_graph.graphml"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Conservative entity alias configuration
# Keys and values are normalized entity names.
#
# Do not add uncertain aliases here. In particular, J58/J5g and
# N2O/N20 variants remain separate until verified against the source.
# ---------------------------------------------------------------------

ENTITY_ALIASES = {
    "sr-71 aircraft": "sr-71",
    "national aeronautics and space administration": "nasa",
    "nasa dryden": "nasa dryden flight research center",
    "generic hypersonic research vehicle": "ghrv",
    "digital performance simulation": "dps",
}

CANONICAL_ENTITY_NAMES = {
    "sr-71": "SR-71",
    "nasa": "NASA",
    "nasa dryden flight research center": "NASA Dryden Flight Research Center",
    "ghrv": "GHRV",
    "dps": "DPS",
}


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------

def normalize_name(name: str) -> str:
    """Normalize an entity name for matching."""
    if not isinstance(name, str):
        return ""

    return re.sub(r"\s+", " ", name.strip()).casefold()


def resolve_entity_id(name: str) -> str:
    """Resolve an entity name through the explicit alias map."""
    normalized = normalize_name(name)

    # Alias targets are canonical names, so one lookup is sufficient.
    return ENTITY_ALIASES.get(normalized, normalized)


def add_unique(items: list, value) -> None:
    """Append a value only if it is not already present."""
    if value not in items:
        items.append(value)


def safe_json(value) -> str:
    """Serialize values for GraphML-compatible string attributes."""
    return json.dumps(value, ensure_ascii=False)


def get_provenance(chunk: dict) -> dict:
    """Return the source information associated with an extraction."""
    return {
        "source": chunk.get("source"),
        "page": chunk.get("page"),
        "chunk_id": chunk.get("chunk_id"),
    }


# ---------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------

def load_extractions(path: Path = EXTRACTIONS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Extraction file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("results"), dict):
        raise ValueError(
            "Unexpected extraction cache format. "
            "Expected a dictionary containing a 'results' dictionary."
        )

    return data["results"]

def load_entity_corrections(
    path: Path = ENTITY_CORRECTIONS_PATH,
) -> dict:
    """
    Load manually verified entities for specific chunks.

    Missing correction files are allowed. This keeps the graph builder
    reusable for datasets that do not require manual corrections.
    """

    if not path.exists():
        logger.info("No entity corrections file found. Continuing without corrections.")
        return {}

    with path.open("r", encoding="utf-8") as file:
        corrections = json.load(file)

    if not isinstance(corrections, dict):
        raise ValueError(
            "Invalid entity corrections format. "
            "Expected a dictionary mapping chunk IDs to entity lists."
        )

    for chunk_id, entities in corrections.items():
        if not isinstance(entities, list):
            raise ValueError(
                f"Invalid corrections for chunk '{chunk_id}'. "
                "Expected a list of entities."
            )

    logger.info(
        "Loaded entity corrections for %d chunks.",
        len(corrections),
    )

    return corrections


def load_chunk_ids(path: Path) -> set[str]:
    """Load valid chunk IDs from a chunks.json file."""
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError("chunks.json must contain a JSON list.")

    return {
        chunk["chunk_id"]
        for chunk in chunks
        if isinstance(chunk, dict) and isinstance(chunk.get("chunk_id"), str)
    }


# ---------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------

def build_knowledge_graph(
    extraction_results: dict,
    entity_corrections: dict | None = None,
    valid_chunk_ids: Iterable[str] | None = None,
):
    if entity_corrections is None:
        entity_corrections = {}

    if not isinstance(entity_corrections, dict):
        raise ValueError("entity_corrections must be a dictionary.")

    allowed_chunk_ids = (
        set(valid_chunk_ids) if valid_chunk_ids is not None else None
    )

    graph = nx.MultiDiGraph()

    diagnostics = {
        "malformed_entities": [],
        "malformed_relationships": [],
        "unmatched_relationships": [],
        "collapsed_alias_relationships": [],
        "stale_chunks": [],
    }

    successful_chunks = 0
    failed_or_skipped_chunks = 0

    # Keep original entity names and metadata for each canonical node.
    node_data = {}

    # Relationships are processed after all nodes have been collected.
    pending_relationships = []

    for chunk_id, cache_entry in extraction_results.items():

        if allowed_chunk_ids is not None and chunk_id not in allowed_chunk_ids:
            diagnostics["stale_chunks"].append(chunk_id)
            continue

        if not isinstance(cache_entry, dict):
            failed_or_skipped_chunks += 1
            continue

        result = cache_entry.get("result", {})

        if not isinstance(result, dict) or result.get("status") != "success":
            failed_or_skipped_chunks += 1
            continue

        successful_chunks += 1

        provenance = {
            "source": result.get("source"),
            "page": result.get("page"),
            "chunk_id": chunk_id,
        }

        entities = result.get("entities", [])
        relationships = result.get("relationships", [])

        # Add manually verified entities for this specific chunk.
        corrections = entity_corrections.get(chunk_id, [])

        if not isinstance(corrections, list):
            diagnostics["malformed_entities"].append({
                "chunk_id": chunk_id,
                "reason": "Entity corrections must be a list.",
            })
            corrections = []

        if not isinstance(entities, list):
            diagnostics["malformed_entities"].append({
                "chunk_id": chunk_id,
                "reason": "Entities field is not a list.",
            })
            entities = []

        entities = [*entities, *corrections]

        if not isinstance(relationships, list):
            diagnostics["malformed_relationships"].append({
                "chunk_id": chunk_id,
                "reason": "Relationships field is not a list.",
            })
            relationships = []

        # -------------------------------------------------------------
        # Entity processing
        # -------------------------------------------------------------

        for entity in entities:

            if not isinstance(entity, dict):
                diagnostics["malformed_entities"].append({
                    "chunk_id": chunk_id,
                    "entity": entity,
                    "reason": "Entity is not a dictionary.",
                })
                continue

            name = entity.get("name")

            if not isinstance(name, str) or not name.strip():
                diagnostics["malformed_entities"].append({
                    "chunk_id": chunk_id,
                    "entity": entity,
                    "reason": "Entity has no valid name.",
                })
                continue

            original_name = re.sub(r"\s+", " ", name.strip())
            entity_id = resolve_entity_id(original_name)

            if not entity_id:
                continue

            if entity_id not in node_data:
                # Prefer the canonical name from the alias map.
                canonical_name = CANONICAL_ENTITY_NAMES.get(
                    entity_id,
                    original_name,
                )

                node_data[entity_id] = {
                    "name": canonical_name,
                    "aliases": [],
                    "types": [],
                    "descriptions": [],
                    "mentions": [],
                }

            node = node_data[entity_id]

            add_unique(node["aliases"], original_name)

            entity_type = entity.get("type")
            if isinstance(entity_type, str) and entity_type.strip():
                add_unique(node["types"], entity_type.strip())

            description = entity.get("description")
            if isinstance(description, str) and description.strip():
                add_unique(node["descriptions"], description.strip())

            mention = {
                "source": provenance["source"],
                "page": provenance["page"],
                "chunk_id": chunk_id,
            }

            add_unique(node["mentions"], mention)

        # -------------------------------------------------------------
        # Collect relationships for processing after all entities
        # -------------------------------------------------------------

        for relationship in relationships:

            if not isinstance(relationship, dict):
                diagnostics["malformed_relationships"].append({
                    "chunk_id": chunk_id,
                    "relationship": relationship,
                    "reason": "Relationship is not a dictionary.",
                })
                continue

            pending_relationships.append({
                "relationship": relationship,
                "provenance": provenance,
            })

    # Add all collected nodes to the graph.
    for entity_id, attributes in node_data.items():
        graph.add_node(
            entity_id,
            name=attributes["name"],
            aliases=safe_json(attributes["aliases"]),
            types=safe_json(attributes["types"]),
            descriptions=safe_json(attributes["descriptions"]),
            mentions=safe_json(attributes["mentions"]),
        )

    # -------------------------------------------------------------
    # Relationship processing
    # -------------------------------------------------------------

    for item in pending_relationships:

        relationship = item["relationship"]
        provenance = item["provenance"]

        source_name = relationship.get("source")
        target_name = relationship.get("target")
        relation = relationship.get("relation")

        description = relationship.get("description", "")

        if (
            not isinstance(source_name, str)
            or not source_name.strip()
            or not isinstance(target_name, str)
            or not target_name.strip()
            or not isinstance(relation, str)
            or not relation.strip()
        ):
            diagnostics["malformed_relationships"].append({
                "source": source_name,
                "target": target_name,
                "relation": relation,
                "description": description,
                "provenance": provenance,
                "reason": "Missing or invalid source, target, or relation.",
            })
            continue

        source_id = resolve_entity_id(source_name)
        target_id = resolve_entity_id(target_name)

        source_exists = source_id in graph
        target_exists = target_id in graph

        if not source_exists or not target_exists:

            if not source_exists and not target_exists:
                reason = "Both source and target entities are missing."
            elif not source_exists:
                reason = "Source entity is missing."
            else:
                reason = "Target entity is missing."

            diagnostics["unmatched_relationships"].append({
                "source": source_name,
                "target": target_name,
                "relation": relation,
                "description": description,
                "provenance": provenance,
                "reason": reason,
            })
            continue

        # Alias resolution can turn SAME_AS / ALSO_KNOWN_AS edges into
        # self-references. The alias itself is retained on the node.
        if source_id == target_id:
            if relation.strip().upper() in {
                "SAME_AS",
                "ALSO_KNOWN_AS",
            }:
                diagnostics["collapsed_alias_relationships"].append({
                    "source": source_name,
                    "target": target_name,
                    "relation": relation,
                    "provenance": provenance,
                    "reason": "Relationship endpoints resolve to the same canonical entity.",
                })
                continue

        relation_key = relation.strip().upper()

        # Aggregate repeated relationships with the same endpoints
        # and relation type while preserving their evidence.
        existing_key = None

        for key, edge_data in graph.get_edge_data(
            source_id, target_id, default={}
        ).items():
            if edge_data.get("relation") == relation_key:
                existing_key = key
                break

        evidence = {
            "source": provenance["source"],
            "page": provenance["page"],
            "chunk_id": provenance["chunk_id"],
            "quote": relationship.get("evidence", ""),
        }

        if existing_key is None:
            graph.add_edge(
                source_id,
                target_id,
                key=relation_key,
                relation=relation_key,
                descriptions=safe_json(
                    [description] if description else []
                ),
                evidence=safe_json([evidence]),
            )
        else:
            edge_data = graph[source_id][target_id][existing_key]

            descriptions = json.loads(edge_data["descriptions"])
            evidence_list = json.loads(edge_data["evidence"])

            if description:
                add_unique(descriptions, description)

            add_unique(evidence_list, evidence)

            edge_data["descriptions"] = safe_json(descriptions)
            edge_data["evidence"] = safe_json(evidence_list)

    return (
        graph,
        diagnostics,
        successful_chunks,
        failed_or_skipped_chunks,
    )


# ---------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------


def export_graph(
    graph: nx.MultiDiGraph,
    diagnostics: dict,
    successful_chunks: int,
    failed_or_skipped_chunks: int,
    json_output_path: Path | None = None,
    graphml_output_path: Path | None = None,
):
    if json_output_path is None:
        json_output_path = JSON_OUTPUT_PATH

    if graphml_output_path is None:
        graphml_output_path = GRAPHML_OUTPUT_PATH

    json_output_path.parent.mkdir(parents=True, exist_ok=True)
    graphml_output_path.parent.mkdir(parents=True, exist_ok=True)

    nodes = []

    for node_id, attributes in graph.nodes(data=True):
        nodes.append({
            "id": node_id,
            "name": attributes["name"],
            "aliases": json.loads(attributes["aliases"]),
            "types": json.loads(attributes["types"]),
            "descriptions": json.loads(attributes["descriptions"]),
            "mentions": json.loads(attributes["mentions"]),
        })

    edges = []

    for source, target, key, attributes in graph.edges(
        keys=True, data=True
    ):
        edges.append({
            "source": source,
            "target": target,
            "relation": attributes["relation"],
            "descriptions": json.loads(attributes["descriptions"]),
            "evidence": json.loads(attributes["evidence"]),
        })

    metadata = {
        "successful_chunks": successful_chunks,
        "failed_or_skipped_chunks": failed_or_skipped_chunks,
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "malformed_entities_skipped": len(
            diagnostics["malformed_entities"]
        ),
        "malformed_relationships_skipped": len(
            diagnostics["malformed_relationships"]
        ),
        "unmatched_relationships_skipped": len(
            diagnostics["unmatched_relationships"]
        ),
        "collapsed_alias_relationships": len(
            diagnostics["collapsed_alias_relationships"]
        ),
        "stale_chunks_skipped": len(
            diagnostics.get("stale_chunks", [])
        ),
    }

    output = {
        "metadata": metadata,
        "nodes": nodes,
        "edges": edges,
        "diagnostics": diagnostics,
    }

    with json_output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    nx.write_graphml(graph, graphml_output_path)

    logger.info("JSON graph saved: %s", json_output_path)
    logger.info("GraphML graph saved: %s", graphml_output_path)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Build a knowledge graph from extraction results.")
    parser.add_argument("--extractions", type=Path, default=EXTRACTIONS_PATH)
    parser.add_argument("--corrections", type=Path, default=ENTITY_CORRECTIONS_PATH)
    parser.add_argument("--chunks", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=JSON_OUTPUT_PATH)
    parser.add_argument("--output-graphml", type=Path, default=GRAPHML_OUTPUT_PATH)
    args = parser.parse_args()

    logger.info("Starting knowledge graph construction.")

    extraction_results = load_extractions(args.extractions)
    entity_corrections = load_entity_corrections(args.corrections)
    chunks_path = args.chunks
    if chunks_path is None:
        sibling_chunks = args.extractions.parent / "chunks.json"
        if sibling_chunks.is_file():
            chunks_path = sibling_chunks
    valid_chunk_ids = load_chunk_ids(chunks_path) if chunks_path is not None else None

    (
        graph,
        diagnostics,
        successful_chunks,
        failed_or_skipped_chunks,
    ) = build_knowledge_graph(
        extraction_results,
        entity_corrections,
        valid_chunk_ids=valid_chunk_ids,
    )

    export_graph(
        graph,
        diagnostics,
        successful_chunks,
        failed_or_skipped_chunks,
        json_output_path=args.output_json,
        graphml_output_path=args.output_graphml,
    )

    logger.info("Knowledge graph construction complete.")
    logger.info("Successful chunks processed: %d", successful_chunks)
    logger.info("Failed or skipped chunks: %d", failed_or_skipped_chunks)
    logger.info("Total entities: %d", graph.number_of_nodes())
    logger.info("Total relationships: %d", graph.number_of_edges())
    logger.info(
        "Unmatched relationships skipped: %d",
        len(diagnostics["unmatched_relationships"]),
    )
    logger.info(
        "Malformed entities skipped: %d",
        len(diagnostics["malformed_entities"]),
    )
    logger.info(
        "Malformed relationships skipped: %d",
        len(diagnostics["malformed_relationships"]),
    )
    logger.info(
        "Alias relationships collapsed: %d",
        len(diagnostics["collapsed_alias_relationships"]),
    )


if __name__ == "__main__":
    main()
