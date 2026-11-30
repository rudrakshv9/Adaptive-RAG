import math
import faiss
import numpy as np
import pytest
import networkx as nx
import src.retrieval.hybrid as hybrid_module

from src.retrieval.hybrid import _weight_query_terms
from src.retrieval.hybrid import HybridRetriever, _cosine


def test_filters_generic_and_absent_terms():
    terms, weights, distinctive = _weight_query_terms(
        {"diffusion", "coefficient", "affect", "unknown"},
        {
            "diffusion": 2,
            "coefficient": 1,
            "affect": 8,
        },
        10,
    )

    assert terms == {"diffusion", "coefficient"}
    assert "affect" not in terms
    assert "unknown" not in terms

    assert weights["coefficient"] > weights["diffusion"]
    assert distinctive == {"coefficient", "diffusion"}


def test_falls_back_to_generic_terms_when_no_specific_terms_exist():
    terms, weights, distinctive = _weight_query_terms(
        {"affect", "increase"},
        {"affect": 4, "increase": 6},
        10,
    )

    assert terms == {"affect", "increase"}
    assert set(weights) == terms
    assert len(distinctive) == 2


def test_falls_back_to_absent_terms_when_no_terms_exist_in_corpus():
    terms, weights, distinctive = _weight_query_terms(
        {"unseen"},
        {},
        10,
    )

    assert terms == {"unseen"}
    assert weights["unseen"] == math.log(11) + 1
    assert distinctive == {"unseen"}


def test_empty_query_terms_return_empty_results():
    terms, weights, distinctive = _weight_query_terms(
        set(),
        {},
        10,
    )

    assert terms == set()
    assert weights == {}
    assert distinctive == set()


def test_faiss_scores_match_cosine_similarity():
    """FAISS scores should match the original cosine implementation."""
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.dimensions = 3
    retriever.faiss_chunk_ids = ["chunk_1", "chunk_2", "chunk_3"]

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    faiss.normalize_L2(embeddings)

    retriever.faiss_index = faiss.IndexFlatIP(3)
    retriever.faiss_index.add(embeddings)

    query_vector = [1.0, 2.0, 3.0]

    actual_scores = retriever._faiss_vector_scores(query_vector)

    expected_scores = {
        chunk_id: _cosine(query_vector, embedding.tolist())
        for chunk_id, embedding in zip(
            retriever.faiss_chunk_ids,
            embeddings,
        )
    }

    for chunk_id, expected_score in expected_scores.items():
        assert actual_scores[chunk_id] == pytest.approx(
            expected_score,
            abs=1e-6,
        )


def test_faiss_scores_handle_zero_vectors():
    """Zero embeddings should produce zero cosine similarity."""
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.dimensions = 3
    retriever.faiss_chunk_ids = ["zero_chunk", "normal_chunk"]

    embeddings = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    faiss.normalize_L2(embeddings)

    retriever.faiss_index = faiss.IndexFlatIP(3)
    retriever.faiss_index.add(embeddings)

    scores = retriever._faiss_vector_scores([1.0, 0.0, 0.0])

    assert scores["zero_chunk"] == pytest.approx(0.0, abs=1e-6)
    assert scores["normal_chunk"] == pytest.approx(1.0, abs=1e-6)



def test_networkx_retrieval_preserves_incident_edges(monkeypatch):
    """Graph retrieval should preserve incoming, outgoing and parallel edges."""
    retriever = HybridRetriever.__new__(HybridRetriever)

    chunk_ids = [
        "outgoing_chunk",
        "incoming_chunk",
        "between_seeds_chunk",
        "parallel_chunk",
        "unrelated_chunk",
    ]

    retriever.entries = {
        chunk_id: {"embedding": [1.0]}
        for chunk_id in chunk_ids
    }

    retriever.chunk_by_id = {
        chunk_id: {
            "chunk_id": chunk_id,
            "document_id": "document_1",
            "source": "test.pdf",
            "page": 1,
            "text": "alpha evidence",
        }
        for chunk_id in chunk_ids
    }

    retriever.term_document_frequency = {"alpha": 1}
    retriever.corpus_size = 1
    retriever.source_aliases = {}

    retriever.nodes = {
        node_id: {"id": node_id, "name": node_id}
        for node_id in [
            "seed_a",
            "seed_b",
            "outgoing",
            "incoming",
            "unrelated",
            "outside",
        ]
    }

    retriever.nx_graph = nx.MultiDiGraph()

    retriever.nx_graph.add_nodes_from(retriever.nodes)

    edges = [
        (
            "seed_a",
            "outgoing",
            "outgoing_chunk",
        ),
        (
            "incoming",
            "seed_a",
            "incoming_chunk",
        ),
        (
            "seed_a",
            "seed_b",
            "between_seeds_chunk",
        ),
        (
            "seed_a",
            "outgoing",
            "parallel_chunk",
        ),
        (
            "unrelated",
            "outside",
            "unrelated_chunk",
        ),
    ]

    for index, (source, target, chunk_id) in enumerate(edges):
        edge = {
            "source": source,
            "target": target,
            "relation": "related_to",
            "descriptions": [],
            "evidence": [
                {
                    "chunk_id": chunk_id,
                    "quote": "alpha evidence",
                }
            ],
            "_retrieval_order": index,
        }

        retriever.nx_graph.add_edge(
            source,
            target,
            key=index,
            **edge,
        )

    retriever._query_vector = lambda query: [1.0]
    retriever._faiss_vector_scores = lambda query_vector: {
        chunk_id: 0.9
        for chunk_id in chunk_ids
    }
    retriever._query_entity_scores = lambda query: {
        "seed_a": 1.0,
        "seed_b": 0.9,
    }
    retriever._comparison_documents = lambda *args: []

    monkeypatch.setattr(
        hybrid_module,
        "_weight_query_terms",
        lambda *args: (
            {"alpha"},
            {"alpha": 1.0},
            {"alpha"},
        ),
    )

    monkeypatch.setattr(
        hybrid_module,
        "classify_query_route",
        lambda *args: ("graph_enhanced", "test route"),
    )

    monkeypatch.setattr(
        hybrid_module,
        "rerank_results",
        lambda query, results, **kwargs: results,
    )

    result = retriever.retrieve(
        "alpha",
        vector_top_k=1,
        graph_top_k=10,
        final_top_k=5,
    )

    routing = result["routing"]

    assert routing["graph_evidence_checked_count"] == 4
    assert routing["graph_evidence_accepted_count"] == 4
    assert routing["graph_evidence_rejected_count"] == 0

    assert routing["graph_relationship_count"] == 4

    retrieved_chunk_ids = {
        chunk["chunk_id"]
        for chunk in result["chunks"]
    }

    assert "outgoing_chunk" in retrieved_chunk_ids
    assert "incoming_chunk" in retrieved_chunk_ids
    assert "between_seeds_chunk" in retrieved_chunk_ids
    assert "parallel_chunk" in retrieved_chunk_ids
    assert "unrelated_chunk" not in retrieved_chunk_ids

    relationship_pairs = {
        (item["source"], item["target"])
        for item in result["relationships"]
    }

    assert ("seed_a", "outgoing") in relationship_pairs
    assert ("incoming", "seed_a") in relationship_pairs
    assert ("seed_a", "seed_b") in relationship_pairs

    assert len(result["relationships"]) == 4
