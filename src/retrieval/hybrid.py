
"""Hybrid vector and query-relevant one-hop graph evidence retrieval."""

import json
import math
import re
from pathlib import Path

import faiss
import numpy as np
import networkx as nx

from .reranker import content_terms, rerank_results

from .index import (
    CHUNKS_PATH,
    DEFAULT_DIMENSIONS,
    DEFAULT_MODEL,
    INDEX_PATH,
    embed_texts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_graph.json"
COMPARISON_QUERY = re.compile(
    r"\b(?:compare|compares|compared|comparing|contrast|contrasts|contrasted|"
    r"contrasting|versus|vs\.?)\b",
    re.IGNORECASE,
)
DOCUMENT_PAIR_CUE = re.compile(
    r"\b(?:two|both|these|those|each)\b(?:\s+[\w-]+){0,3}\s+"
    r"\b(?:stud(?:y|ies)|papers?|documents?|reports?|articles?|sources?)\b",
    re.IGNORECASE,
)
GRAPH_INTENT_QUERY = re.compile(
    r"\b(?:control|controls|controlled|controlling|maintain|maintains|maintained|"
    r"position|positions|positioned|regulate|regulates|relationship|relationships|"
    r"interact|interacts|interaction|interactions|cause|causes|caused|affect|affects|"
    r"influence|influences|consist|consists|comprise|comprises|connect|connects|"
    r"component|components|role|roles|function|functions|operate|operates)\b",
    re.IGNORECASE,
)


def classify_query_route(
    query: str,
    source_aliases: dict[str, set[str]] | None = None,
) -> tuple[str, str]:
    """Select a transparent retrieval strategy from the query's visible intent."""
    if _is_multi_document_comparison(query, source_aliases):
        return "source_balanced", "comparison wording requires evidence from multiple sources"
    if GRAPH_INTENT_QUERY.search(query) or re.search(
        r"\bwhat\s+(?:does|do|did)\s+[\w-]+(?:\s+[\w-]+){0,5}\s+do\b",
        query,
        re.IGNORECASE,
    ):
        return "graph_enhanced", "query asks about a relation, role, control, or component"
    return "vector_first", "direct factual lookup"


def _mentioned_source_documents(
    query: str,
    source_aliases: dict[str, set[str]],
) -> list[str]:
    normalized_query = "".join(re.findall(r"[a-z0-9]+", query.casefold()))
    return [
        document_id
        for document_id, aliases in source_aliases.items()
        if any(alias in normalized_query for alias in aliases)
    ]


def _is_multi_document_comparison(
    query: str,
    source_aliases: dict[str, set[str]] | None = None,
) -> bool:
    if not COMPARISON_QUERY.search(query):
        return False
    if DOCUMENT_PAIR_CUE.search(query):
        return True
    if source_aliases:
        return len(_mentioned_source_documents(query, source_aliases)) >= 2
    return False


def _weight_query_terms(
    query_terms: set[str],
    term_document_frequency: dict[str, int],
    corpus_size: int,
) -> tuple[set[str], dict[str, float], set[str]]:
    """Filter and weight query terms using corpus-level inverse document frequency."""
    generic_query_terms = {
        "affect", "effect", "impact",
        "increase", "increasing", "increased",
        "decrease", "decreasing", "decreased",
        "investigate", "investigated", "investigating",
        "study", "studied", "examine", "examined",
        "describe", "described", "show", "shown",
        "using", "used", "based", "inter",
    }

    weighted_query_terms = query_terms - generic_query_terms

    # Ignore terms absent from the corpus.
    weighted_query_terms = {
        term for term in weighted_query_terms
        if term_document_frequency.get(term, 0) > 0
    }

    if not weighted_query_terms:
        weighted_query_terms = {
            term for term in query_terms
            if term_document_frequency.get(term, 0) > 0
        }

    if not weighted_query_terms:
        weighted_query_terms = query_terms

    query_term_weights = {
        term: math.log(
            (corpus_size + 1)
            / (term_document_frequency.get(term, 0) + 1)
        ) + 1
        for term in weighted_query_terms
    }

    distinctive_terms = set(
        sorted(
            weighted_query_terms,
            key=lambda term: (query_term_weights[term], term),
            reverse=True,
        )[:min(2, len(weighted_query_terms))]
    )

    return weighted_query_terms, query_term_weights, distinctive_terms


def _cosine(left: list[float], right: list[float]) -> float:
    """Reference cosine implementation retained for testing and benchmarking."""
    if len(left) != len(right):
        raise ValueError("Query and document embedding dimensions do not match.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required retrieval file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _is_figure_ocr(text: str) -> bool:
    """Spot short, diagram-dominated chunks without dropping their source text."""
    figure_count = len(re.findall(r"\bFIGURE\s+\d+", text, flags=re.IGNORECASE))
    if figure_count < 2 or len(text.split()) > 90:
        return False
    noisy_runs = len(re.findall(r"_{2,}|/{2,}|\\{2,}|-{3,}", text))
    scan_codes = len(
        re.findall(r"\b(?:[A-Z]{1,5}\d{2,}(?:-\d+)+|[A-Z]{1,3}-\d{4,})\b", text)
    )
    return noisy_runs >= 2 or scan_codes > 0


def _source_name_aliases(source: str) -> set[str]:
    """Build generic searchable aliases from a source filename."""
    tokens = re.findall(r"[a-z]+|[0-9]+", Path(source).stem.casefold())
    aliases = {token for token in tokens if len(token) >= 4}
    for start in range(len(tokens)):
        for end in range(start + 2, min(len(tokens), start + 3) + 1):
            alias = "".join(tokens[start:end])
            if len(alias) >= 2 and re.search(r"[a-z]", alias) and re.search(r"\d", alias):
                aliases.add(alias)
            elif len(alias) >= 5:
                aliases.add(alias)
    return aliases


class HybridRetriever:
    """Retrieve original chunk text and add graph evidence for matching concepts."""

    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        index_path: Path = INDEX_PATH,
        graph_path: Path = GRAPH_PATH,
        model: str = DEFAULT_MODEL,
        dimensions: int = DEFAULT_DIMENSIONS,
        client=None,
    ):
        self.model = model
        self.dimensions = dimensions
        self.client = client
        self.chunks_path = Path(chunks_path).resolve()
        self.index_path = Path(index_path).resolve()
        self.graph_path = Path(graph_path).resolve()
        self.chunks = _read_json(self.chunks_path)
        index = _read_json(self.index_path)
        self.graph = _read_json(self.graph_path)

        if index.get("format_version") != 1:
            raise ValueError("Unsupported vector index format.")
        if index.get("model") != model or index.get("dimensions") != dimensions:
            raise ValueError("Vector index configuration differs; rebuild the vector index.")

        self.entries = index.get("entries", {})
        self.chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}

        self.term_document_frequency = {}
        for chunk in self.chunks:
            terms = content_terms(chunk.get("text", ""))
            for term in terms:
                self.term_document_frequency[term] = (
                    self.term_document_frequency.get(term, 0) + 1
                )

        self.corpus_size = len(self.chunks)

        if set(self.chunk_by_id) != set(self.entries):
            raise ValueError("Vector index does not match chunks.json; rebuild the vector index.")

        # Build an exact FAISS inner-product index from cached embeddings.
        # Normalized vectors make inner product equivalent to cosine similarity.
        self.faiss_chunk_ids = list(self.entries)

        if self.faiss_chunk_ids:
            try:
                embeddings = np.asarray(
                    [
                        self.entries[chunk_id]["embedding"]
                        for chunk_id in self.faiss_chunk_ids
                    ],
                    dtype=np.float32,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Vector index contains invalid embeddings."
                ) from exc

            if embeddings.shape != (len(self.faiss_chunk_ids), dimensions):
                raise ValueError(
                    "Vector index contains invalid embedding dimensions."
                )

            if not np.isfinite(embeddings).all():
                raise ValueError(
                    "Vector index contains non-finite embeddings."
                )

            faiss.normalize_L2(embeddings)

            self.faiss_index = faiss.IndexFlatIP(dimensions)
            self.faiss_index.add(embeddings)
        else:
            self.faiss_index = None

        self.nodes = {node["id"]: node for node in self.graph.get("nodes", [])}
        self.edges = self.graph.get("edges", [])

        # Build a directed multigraph while preserving the original JSON data.
        self.nx_graph = nx.MultiDiGraph()

        for node_id, node in self.nodes.items():
            self.nx_graph.add_node(node_id, **node)

        for edge_index, edge in enumerate(self.edges):
            source = edge.get("source")
            target = edge.get("target")

            if source is None or target is None:
                continue

            edge_attributes = dict(edge)
            edge_attributes["_retrieval_order"] = edge_index

            self.nx_graph.add_edge(
                source,
                target,
                key=edge_index,
                **edge_attributes,
            )

        self.document_sources = {}
        for chunk in self.chunks:
            document_id = chunk.get("document_id") or chunk.get("source")
            if document_id:
                self.document_sources.setdefault(document_id, chunk.get("source", ""))

        self.source_aliases = {
            document_id: _source_name_aliases(source)
            for document_id, source in self.document_sources.items()
        }

    def _query_vector(self, query: str) -> list[float]:
        return embed_texts(
            [query],
            model=self.model,
            dimensions=self.dimensions,
            task_type="RETRIEVAL_QUERY",
            client=self.client,
        )[0]

    def _faiss_vector_scores(
        self,
        query_vector: list[float],
    ) -> dict[str, float]:
        """Return exact FAISS cosine-similarity scores for all indexed chunks."""
        if self.faiss_index is None:
            return {}

        try:
            query = np.asarray(
                query_vector,
                dtype=np.float32,
            ).reshape(1, -1)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid query embedding.") from exc

        if query.shape[1] != self.dimensions:
            raise ValueError(
                "Query embedding dimensions do not match the index."
            )

        if not np.isfinite(query).all():
            raise ValueError(
                "Query embedding contains non-finite values."
            )

        faiss.normalize_L2(query)

        scores, indices = self.faiss_index.search(
            query,
            len(self.faiss_chunk_ids),
        )

        return {
            self.faiss_chunk_ids[int(index)]: float(score)
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        }

    def _query_entity_scores(self, query: str) -> dict[str, float]:
        query_terms = content_terms(query)
        if not query_terms:
            return {}

        folded_query = query.casefold()
        scores = {}

        for node_id, node in self.nodes.items():
            names = [node.get("name", ""), *node.get("aliases", [])]
            exact_name = any(
                name and re.search(
                    r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)",
                    folded_query,
                )
                for name in names
            )
            if exact_name:
                scores[node_id] = 1.0
                continue

            fields = [
                *[name for name in names if isinstance(name, str)],
                *[value for value in node.get("descriptions", []) if isinstance(value, str)],
                *[value for value in node.get("types", []) if isinstance(value, str)],
            ]
            field_overlaps = [query_terms & content_terms(field) for field in fields]
            best_overlap = max(
                (len(overlap) for overlap in field_overlaps),
                default=0,
            )
            if best_overlap >= 2:
                scores[node_id] = 0.5 + 0.5 * best_overlap / len(query_terms)

        return scores

    def _comparison_documents(
        self,
        query: str,
        ranked_vector_hits: list[tuple[str, float, float]],
        final_top_k: int,
    ) -> list[str]:
        """Choose documents that should each contribute evidence to a comparison."""
        if not _is_multi_document_comparison(query, self.source_aliases):
            return []

        mentioned = _mentioned_source_documents(query, self.source_aliases)
        best_by_document = {}

        for hit in ranked_vector_hits:
            chunk_id, _, score = hit
            chunk = self.chunk_by_id[chunk_id]
            document_id = chunk.get("document_id") or chunk.get("source")
            if document_id and (
                document_id not in best_by_document
                or score > best_by_document[document_id][2]
            ):
                best_by_document[document_id] = hit

        ranked_documents = sorted(
            best_by_document,
            key=lambda document_id: best_by_document[document_id][2],
            reverse=True,
        )

        selected = [
            document_id
            for document_id in mentioned
            if document_id in best_by_document
        ]
        for document_id in ranked_documents:
            if len(selected) >= max(2, len(mentioned)):
                break
            if document_id not in selected:
                selected.append(document_id)

        return selected[:final_top_k]

    def retrieve(
        self,
        query: str,
        vector_top_k: int = 12,
        graph_top_k: int = 5,
        final_top_k: int = 8,
    ) -> dict:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if min(vector_top_k, graph_top_k, final_top_k) < 1:
            raise ValueError("top-k values must be positive.")

        query = query.strip()
        query_terms = content_terms(query)

        (
            weighted_query_terms,
            query_term_weights,
            distinctive_terms,
        ) = _weight_query_terms(
            query_terms,
            self.term_document_frequency,
            self.corpus_size,
        )

        total_query_weight = sum(query_term_weights.values())

        query_vector = self._query_vector(query)

        vector_hits = []
        raw_vector_scores = {}

        faiss_scores = self._faiss_vector_scores(query_vector)

        for chunk_id in self.entries:
            raw_score = faiss_scores[chunk_id]
            raw_vector_scores[chunk_id] = raw_score

            text = self.chunk_by_id[chunk_id].get("text", "")
            ranking_score = raw_score * (
                0.45 if _is_figure_ocr(text) else 1.0
            )
            vector_hits.append(
                (chunk_id, raw_score, ranking_score)
            )

        vector_hits.sort(key=lambda item: item[2], reverse=True)
        all_vector_hits = vector_hits
        vector_hits = all_vector_hits[:vector_top_k]

        base_route, route_reason = classify_query_route(query, self.source_aliases)

        lexical_anchor_count = sum(
            bool(query_terms & content_terms(self.chunk_by_id[hit[0]].get("text", "")))
            for hit in vector_hits[:3]
        )

        selected_route = base_route
        fallback_reason = None

        if base_route == "vector_first" and query_terms and lexical_anchor_count == 0:
            selected_route = "vector_graph_fallback"
            fallback_reason = "no query-term overlap in the top three vector candidates"

        comparison_documents = self._comparison_documents(
            query,
            all_vector_hits,
            final_top_k,
        )

        balanced_chunk_by_document = {}

        if comparison_documents:
            hits_by_document = {}

            for hit in all_vector_hits:
                chunk_id, _, _ = hit
                chunk = self.chunk_by_id[chunk_id]
                document_id = chunk.get("document_id") or chunk.get("source")
                if document_id in comparison_documents:
                    hits_by_document.setdefault(document_id, []).append(hit)

            selected_chunk_ids = {hit[0] for hit in vector_hits}

            for document_id in comparison_documents:
                document_hits = hits_by_document.get(document_id, [])
                if not document_hits:
                    continue

                best_semantic_hit = max(document_hits, key=lambda hit: hit[2])
                best_lexical_hit = max(
                    document_hits,
                    key=lambda hit: (
                        len(
                            query_terms
                            & content_terms(self.chunk_by_id[hit[0]].get("text", ""))
                        ),
                        hit[2],
                    ),
                )

                balanced_chunk_by_document[document_id] = (
                    best_lexical_hit[0]
                    if query_terms & content_terms(
                        self.chunk_by_id[best_lexical_hit[0]].get("text", "")
                    )
                    else best_semantic_hit[0]
                )

                for hit in (best_semantic_hit, best_lexical_hit):
                    if hit[0] not in selected_chunk_ids:
                        vector_hits.append(hit)
                        selected_chunk_ids.add(hit[0])

        vector_scores = {
            chunk_id: ranking
            for chunk_id, _, ranking in vector_hits
        }

        graph_enabled = selected_route != "vector_first"
        seed_scores = self._query_entity_scores(query) if graph_enabled else {}
        related_node_scores = dict(seed_scores)

        graph_chunk_scores = {}
        edge_candidates = []

        graph_evidence_checked_count = 0
        graph_evidence_accepted_count = 0
        graph_evidence_rejected_count = 0

        minimum_weighted_relevance = 0.35

        # Retrieve only edges incident to matched seed entities.
        # The dictionary prevents duplicate processing when both endpoints
        # are seed entities.
        incident_edges = {}

        for node_id in seed_scores:
            if node_id not in self.nx_graph:
                continue

            for source, target, key, edge_data in self.nx_graph.out_edges(
                node_id,
                keys=True,
                data=True,
            ):
                incident_edges[key] = edge_data

            for source, target, key, edge_data in self.nx_graph.in_edges(
                node_id,
                keys=True,
                data=True,
            ):
                incident_edges[key] = edge_data

        # Preserve original JSON edge order for deterministic tie handling.
        ordered_edges = sorted(
            incident_edges.values(),
            key=lambda edge: edge["_retrieval_order"],
        )

        for edge in ordered_edges:
            source = edge.get("source")
            target = edge.get("target")

            matched = [
                node_id
                for node_id in (source, target)
                if node_id in seed_scores
            ]
            if not matched:
                continue

            strength = max(seed_scores[node_id] for node_id in matched)
            relevant_evidence = []

            for evidence in edge.get("evidence", []):
                graph_evidence_checked_count += 1

                chunk_id = evidence.get("chunk_id")
                if chunk_id not in self.chunk_by_id:
                    graph_evidence_rejected_count += 1
                    continue

                chunk_text = self.chunk_by_id[chunk_id].get("text", "")
                evidence_quote = evidence.get("quote", "")
                evidence_text = (
                    evidence_quote
                    if isinstance(evidence_quote, str) and evidence_quote.strip()
                    else chunk_text
                )

                evidence_terms = content_terms(evidence_text)
                matched_terms = weighted_query_terms & evidence_terms

                weighted_relevance = (
                    sum(query_term_weights[term] for term in matched_terms)
                    / total_query_weight
                    if total_query_weight
                    else 0.0
                )

                has_distinctive_match = bool(
                    matched_terms & distinctive_terms
                )

                if (
                    not has_distinctive_match
                    or weighted_relevance < minimum_weighted_relevance
                ):
                    graph_evidence_rejected_count += 1
                    continue

                graph_evidence_accepted_count += 1
                relevant_evidence.append(evidence)

                evidence_strength = strength * (
                    0.5 + 0.5 * weighted_relevance
                )
                graph_chunk_scores[chunk_id] = max(
                    graph_chunk_scores.get(chunk_id, 0.0),
                    evidence_strength * 0.85,
                )

            if not relevant_evidence:
                continue

            neighbor_id = target if source in seed_scores else source
            related_node_scores[neighbor_id] = max(
                related_node_scores.get(neighbor_id, 0.0),
                strength * 0.7,
            )

            filtered_edge = dict(edge)
            filtered_edge["evidence"] = relevant_evidence
            edge_candidates.append((strength, filtered_edge))

        edge_candidates.sort(key=lambda item: item[0], reverse=True)

        relationships = []
        for _, edge in edge_candidates[:graph_top_k]:
            relationships.append({
                "source": self.nodes.get(
                    edge.get("source"), {}
                ).get("name", edge.get("source")),
                "relation": edge.get("relation"),
                "target": self.nodes.get(
                    edge.get("target"), {}
                ).get("name", edge.get("target")),
                "descriptions": edge.get("descriptions", []),
                "evidence": edge.get("evidence", []),
            })

        graph_candidates = sorted(
            graph_chunk_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:graph_top_k]

        vector_candidate_ids = set(vector_scores)
        graph_candidate_ids = {
            chunk_id
            for chunk_id, _ in graph_candidates
        }
        graph_only_candidate_ids = graph_candidate_ids - vector_candidate_ids

        # Vector-first queries retain the ordered vector candidate list.
        # Graph-enhanced routes use the union of vector and graph candidates.
        if selected_route == "vector_first":
            candidate_ids = [
                chunk_id
                for chunk_id, _, _ in vector_hits
            ]
            route_weights = {
                "vector_weight": 1.0,
                "graph_weight": 0.0,
                "lexical_weight": 0.0,
            }
        else:
            candidate_ids = list(vector_candidate_ids | graph_candidate_ids)
            route_weights = {
                "vector_weight": 0.45,
                "graph_weight": 0.35,
                "lexical_weight": 0.20,
            }

        results = []

        for chunk_id in candidate_ids:
            chunk = self.chunk_by_id[chunk_id]
            vector_score = raw_vector_scores.get(chunk_id)
            vector_ranking_score = vector_scores.get(chunk_id)
            graph_score = graph_chunk_scores.get(chunk_id)

            results.append({
                "chunk_id": chunk_id,
                "document_id": chunk.get("document_id"),
                "source": chunk.get("source"),
                "page": chunk.get("page"),
                "text": chunk.get("text"),
                "vector_score": vector_score,
                "vector_rank_score": vector_ranking_score,
                "graph_score": graph_score,
                "score": max(
                    vector_ranking_score if vector_ranking_score is not None else -1.0,
                    graph_score if graph_score is not None else -1.0,
                ),
                "retrieved_by": [
                    *(["vector"] if vector_ranking_score is not None else []),
                    *(["graph"] if graph_score is not None else []),
                ],
            })

        # Only graph-enhanced routes receive hybrid reranking.
        # Vector-first routes already follow their original vector order.
        if selected_route != "vector_first":
            results = rerank_results(query, results, **route_weights)

        final_chunk_ids = {
            item["chunk_id"]
            for item in results[:final_top_k]
        }
        graph_only_final_ids = graph_only_candidate_ids & final_chunk_ids

        # Preserve the existing comparison-query source balancing behaviour.
        source_balanced_chunk_ids = []

        if comparison_documents:
            required = []

            for document_id in comparison_documents:
                preferred_chunk_id = balanced_chunk_by_document.get(document_id)
                candidate = next(
                    (
                        item for item in results
                        if item["chunk_id"] == preferred_chunk_id
                    ),
                    None,
                )

                if candidate is None:
                    candidate = next(
                        (
                            item for item in results
                            if item.get("document_id") == document_id
                        ),
                        None,
                    )

                if candidate and candidate["chunk_id"] not in {
                    item["chunk_id"] for item in required
                }:
                    required.append(candidate)

            if len(required) <= final_top_k:
                source_balanced_chunk_ids = [
                    item["chunk_id"]
                    for item in required
                ]
                required_ids = {
                    item["chunk_id"]
                    for item in required
                }
                remaining = [
                    item for item in results
                    if item["chunk_id"] not in required_ids
                ]

                results = sorted(
                    [
                        *required,
                        *remaining[:max(0, final_top_k - len(required))],
                    ],
                    key=lambda item: item["score"],
                    reverse=True,
                )

        entities = []
        for node_id, score in sorted(
            related_node_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:graph_top_k]:
            node = self.nodes.get(node_id, {})
            entities.append({
                "id": node_id,
                "name": node.get("name", node_id),
                "score": score,
            })

        return {
            "query": query,
            "routing": {
                "base_route": base_route,
                "selected_route": selected_route,
                "route_reason": route_reason,
                "fallback_triggered": fallback_reason is not None,
                "fallback_reason": fallback_reason,
                "vector_lexical_anchor_count_top3": lexical_anchor_count,
                "graph_enabled": graph_enabled,
                "graph_candidate_count": len(graph_chunk_scores),
                "vector_candidate_count": len(vector_candidate_ids),
                "graph_selected_candidate_count": len(graph_candidate_ids),
                "graph_only_candidate_count": len(graph_only_candidate_ids),
                "graph_only_final_count": len(graph_only_final_ids),
                "graph_evidence_checked_count": graph_evidence_checked_count,
                "graph_evidence_accepted_count": graph_evidence_accepted_count,
                "graph_evidence_rejected_count": graph_evidence_rejected_count,
                "graph_relationship_count": len(relationships),
                "rerank_weights": route_weights,
            },
            "chunks": results[:final_top_k],
            "source_balanced_chunk_ids": source_balanced_chunk_ids,
            "entities": entities,
            "relationships": relationships,
        }
