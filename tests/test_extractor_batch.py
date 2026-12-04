import json
from types import SimpleNamespace

import pytest

from src.graph import extractor


class FakeModels:
    def __init__(self, response_text):
        self.response_text = response_text
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.response_text)


class FakeClient:
    def __init__(self, response_text):
        self.models = FakeModels(response_text)


def _chunks():
    return [
        {"chunk_id": "doc-a_p1_c0", "source": "a.pdf", "page": 1, "text": "The rotor drives the shaft."},
        {"chunk_id": "doc-b_p3_c1", "source": "b.pdf", "page": 3, "text": "The pump supplies hydraulic pressure."},
        {"chunk_id": "doc-c_p9_c2", "source": "c.pdf", "page": 9, "text": "The report records the accident date."},
    ]


def test_grouped_response_is_mapped_by_chunk_id_not_response_order(monkeypatch):
    chunks = _chunks()
    response = {
        "results": [
            {"chunk_id": "doc-c_p9_c2", "entities": [{"name": "Accident", "type": "EVENT"}], "relationships": []},
            {"chunk_id": "doc-a_p1_c0", "entities": [{"name": "Rotor", "type": "TECHNOLOGY"}], "relationships": []},
            {"chunk_id": "doc-b_p3_c1", "entities": [{"name": "Pump", "type": "TECHNOLOGY"}], "relationships": []},
        ]
    }
    fake_client = FakeClient(json.dumps(response))
    monkeypatch.setattr(extractor, "client", fake_client)
    monkeypatch.setattr(extractor, "wait_for_request_slot", lambda: None)

    results = extractor.extract_graph_batch(chunks, model="test-model")

    assert len(fake_client.models.calls) == 1
    assert set(results) == {chunk["chunk_id"] for chunk in chunks}
    assert results["doc-a_p1_c0"]["source"] == "a.pdf"
    assert results["doc-a_p1_c0"]["page"] == 1
    assert results["doc-a_p1_c0"]["entities"][0]["name"] == "Rotor"
    assert results["doc-b_p3_c1"]["source"] == "b.pdf"
    assert results["doc-b_p3_c1"]["page"] == 3
    assert results["doc-b_p3_c1"]["entities"][0]["name"] == "Pump"
    assert results["doc-c_p9_c2"]["source"] == "c.pdf"
    assert results["doc-c_p9_c2"]["page"] == 9

    request_chunks = json.loads(fake_client.models.calls[0]["contents"])["chunks"]
    assert [chunk["chunk_id"] for chunk in request_chunks] == [chunk["chunk_id"] for chunk in chunks]


def test_grouped_response_rejects_missing_unknown_and_duplicate_chunk_ids():
    chunks = _chunks()[:2]
    with pytest.raises(ValueError, match="omitted chunk_id"):
        extractor.parse_batch_extraction_response(
            json.dumps({"results": [{"chunk_id": chunks[0]["chunk_id"]}]}), chunks
        )
    with pytest.raises(ValueError, match="unknown chunk_id"):
        extractor.parse_batch_extraction_response(
            json.dumps({"results": [
                {"chunk_id": chunks[0]["chunk_id"]},
                {"chunk_id": "wrong-id"},
            ]}), chunks
        )
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        extractor.parse_batch_extraction_response(
            json.dumps({"results": [
                {"chunk_id": chunks[0]["chunk_id"]},
                {"chunk_id": chunks[0]["chunk_id"]},
            ]}), chunks
        )


def test_pending_chunks_are_grouped_without_dropping_or_reordering():
    pending = [(chunk, f"fingerprint-{i}") for i, chunk in enumerate(_chunks() * 3)]
    groups = extractor.group_pending_chunks(pending, 4)
    flattened = [item for group in groups for item in group]

    assert [len(group) for group in groups] == [4, 4, 1]
    assert flattened == pending


def test_group_size_is_capped_at_four():
    with pytest.raises(ValueError, match="at most 4"):
        extractor.extract_graph_batch(_chunks() + _chunks()[:2])

def test_invalid_grouped_response_falls_back_and_keeps_chunk_attribution(monkeypatch):
    chunks = _chunks()

    class FallbackModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            if isinstance(kwargs["contents"], str) and kwargs["contents"].startswith('{'):
                request_chunks = json.loads(kwargs["contents"])["chunks"]
            else:
                request_chunks = []
            if len(request_chunks) > 1:
                duplicate_id = request_chunks[0]["chunk_id"]
                return SimpleNamespace(text=json.dumps({"results": [
                    {"chunk_id": duplicate_id, "entities": [], "relationships": []},
                    {"chunk_id": duplicate_id, "entities": [], "relationships": []},
                ]}))
            return SimpleNamespace(text=json.dumps({
                "entities": [{"name": "singleton"}], "relationships": []
            }))

    fake_client = SimpleNamespace(models=FallbackModels())
    monkeypatch.setattr(extractor, "client", fake_client)
    monkeypatch.setattr(extractor, "wait_for_request_slot", lambda: None)

    results = extractor.extract_graph_batch(chunks)

    # First the three-chunk request is rejected, then the left singleton
    # succeeds, and the remaining pair is split into two singletons.
    assert len(fake_client.models.calls) == 5
    assert set(results) == {chunk["chunk_id"] for chunk in chunks}
    for chunk in chunks:
        result = results[chunk["chunk_id"]]
        assert result["status"] == "success"
        assert result["source"] == chunk["source"]
        assert result["page"] == chunk["page"]
        assert result["entities"][0]["name"] == "singleton"

def test_relationship_with_valid_evidence_is_preserved():
    chunk = {
        "chunk_id": "test_p1_c0",
        "source": "test.pdf",
        "page": 1,
        "text": (
            "The engine-driven pump supplies pressurized fluid "
            "to the distribution manifold."
        ),
    }

    payload = {
        "entities": [
            {"name": "Engine-driven pump", "type": "COMPONENT"},
            {"name": "Distribution manifold", "type": "COMPONENT"},
        ],
        "relationships": [
            {
                "source": "Engine-driven pump",
                "relation": "SUPPLIES",
                "target": "Distribution manifold",
                "description": "The pump supplies the manifold.",
                "evidence": (
                    "The engine-driven pump supplies pressurized fluid "
                    "to the distribution manifold."
                ),
            }
        ],
    }

    result = extractor.validate_extraction_payload(payload, chunk)

    assert len(result["entities"]) == 2
    assert len(result["relationships"]) == 1
    assert result["validation"]["rejected_relationship_count"] == 0


def test_relationship_without_evidence_is_rejected():
    chunk = {
        "chunk_id": "test_p1_c0",
        "source": "test.pdf",
        "page": 1,
        "text": "The pump supplies fluid to the manifold.",
    }

    payload = {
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
            }
        ],
    }

    result = extractor.validate_extraction_payload(payload, chunk)

    assert result["relationships"] == []
    assert result["validation"]["rejected_relationship_count"] == 1
    assert (
        result["validation"]["rejected_relationships"][0]["reason"]
        == "Missing or empty evidence quote."
    )


def test_relationship_with_unsupported_evidence_is_rejected():
    chunk = {
        "chunk_id": "test_p1_c0",
        "source": "test.pdf",
        "page": 1,
        "text": "The pump supplies fluid to the manifold.",
    }

    payload = {
        "entities": [
            {"name": "Pump", "type": "COMPONENT"},
            {"name": "Manifold", "type": "COMPONENT"},
        ],
        "relationships": [
            {
                "source": "Pump",
                "relation": "MAINTAINS",
                "target": "Manifold",
                "description": "The pump maintains the manifold.",
                "evidence": "The pump maintains manifold pressure.",
            }
        ],
    }

    result = extractor.validate_extraction_payload(payload, chunk)

    assert result["relationships"] == []
    assert (
        result["validation"]["rejected_relationships"][0]["reason"]
        == "Evidence quote does not appear in the source chunk."
    )


def test_relationship_with_unextracted_endpoint_is_rejected():
    chunk = {
        "chunk_id": "test_p1_c0",
        "source": "test.pdf",
        "page": 1,
        "text": "The pump supplies fluid to the manifold.",
    }

    payload = {
        "entities": [
            {"name": "Pump", "type": "COMPONENT"},
            {"name": "Manifold", "type": "COMPONENT"},
        ],
        "relationships": [
            {
                "source": "Pump",
                "relation": "SUPPLIES",
                "target": "Reservoir",
                "description": "The pump supplies the reservoir.",
                "evidence": "The pump supplies fluid to the manifold.",
            }
        ],
    }

    result = extractor.validate_extraction_payload(payload, chunk)

    assert result["relationships"] == []
    assert (
        result["validation"]["rejected_relationships"][0]["reason"]
        == "Target entity was not extracted from this chunk."
    )


def test_invalid_relationship_does_not_discard_valid_relationship():
    chunk = {
        "chunk_id": "test_p1_c0",
        "source": "test.pdf",
        "page": 1,
        "text": (
            "The pump supplies fluid to the manifold. "
            "The filter removes contaminants from the fluid."
        ),
    }

    payload = {
        "entities": [
            {"name": "Pump", "type": "COMPONENT"},
            {"name": "Manifold", "type": "COMPONENT"},
            {"name": "Filter", "type": "COMPONENT"},
            {"name": "Fluid", "type": "CONCEPT"},
        ],
        "relationships": [
            {
                "source": "Pump",
                "relation": "SUPPLIES",
                "target": "Manifold",
                "description": "The pump supplies the manifold.",
                "evidence": "The pump supplies fluid to the manifold.",
            },
            {
                "source": "Filter",
                "relation": "MAINTAINS",
                "target": "Fluid",
                "description": "Unsupported relationship.",
                "evidence": "The filter maintains fluid pressure.",
            },
        ],
    }

    result = extractor.validate_extraction_payload(payload, chunk)

    assert len(result["relationships"]) == 1
    assert result["relationships"][0]["relation"] == "SUPPLIES"
    assert result["validation"]["accepted_relationship_count"] == 1
    assert result["validation"]["rejected_relationship_count"] == 1


def test_evidence_matching_tolerates_whitespace_and_case():
    chunk = {
        "chunk_id": "test_p1_c0",
        "source": "test.pdf",
        "page": 1,
        "text": "The pump supplies\nfluid to the manifold.",
    }

    payload = {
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
                "evidence": "THE PUMP SUPPLIES fluid to the manifold.",
            }
        ],
    }

    result = extractor.validate_extraction_payload(payload, chunk)

    assert len(result["relationships"]) == 1

def test_relationship_validation_checks_endpoints_and_self_loops():
    chunk = {
        "chunk_id": "test_chunk",
        "source": "test.pdf",
        "page": 1,
        "text": (
            "The pressure regulator supplies fluid to the accumulator. "
            "The pressure regulator maintains system pressure within "
            "the specified operating band. "
            "Hydraulic components are sensitive to contamination."
        ),
    }

    payload = {
        "entities": [
            {"name": "Pressure regulator"},
            {"name": "Accumulator"},
            {"name": "Hydraulic components"},
        ],
        "relationships": [
            {
                "source": "Pressure regulator",
                "relation": "SUPPLIES",
                "target": "Accumulator",
                "evidence": (
                    "The pressure regulator supplies fluid to the accumulator."
                ),
            },
            {
                "source": "Pressure regulator",
                "relation": "MAINTAINS",
                "target": "Accumulator",
                "evidence": (
                    "The pressure regulator maintains system pressure "
                    "within the specified operating band."
                ),
            },
            {
                "source": "Hydraulic components",
                "relation": "SENSITIVE_TO",
                "target": "Hydraulic components",
                "evidence": (
                    "Hydraulic components are sensitive to contamination."
                ),
            },
        ],
    }

    result = extractor.validate_extraction_payload(payload, chunk)

    assert len(result["relationships"]) == 1
    assert result["relationships"][0]["relation"] == "SUPPLIES"

    validation = result["validation"]

    assert validation["accepted_relationship_count"] == 1
    assert validation["rejected_relationship_count"] == 2

    reasons = [
        item["reason"]
        for item in validation["rejected_relationships"]
    ]

    assert "Evidence quote does not mention the target entity." in reasons
    assert "Self-referential relationship is not allowed." in reasons


def test_extractor_import_does_not_initialize_gemini_client_without_api_key(
    monkeypatch, tmp_path
):
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[1])
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GEMINI_API_KEY", "GOOGLE_API_KEY"}
    }
    env["PYTHONPATH"] = repo_root
    script = (
        "import src.graph.extractor as ext; "
        "assert ext.client is None"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_run_bulk_extraction_prunes_stale_chunk_entries(tmp_path, monkeypatch):
    chunks_path = tmp_path / "chunks.json"
    cache_path = tmp_path / "graph_extractions.json"

    active_chunk = {
        "chunk_id": "doc_p1_c0",
        "source": "doc.pdf",
        "page": 1,
        "text": "The pump supplies hydraulic fluid to the actuator.",
    }
    chunks_path.write_text(json.dumps([active_chunk]), encoding="utf-8")

    fingerprint = extractor.get_chunk_fingerprint(active_chunk, "test-model")
    stale_cache = {
        "format_version": 1,
        "results": {
            "doc_p1_c0": {
                "fingerprint": fingerprint,
                "result": {
                    "status": "success",
                    "chunk_id": "doc_p1_c0",
                    "source": "doc.pdf",
                    "page": 1,
                    "entities": [],
                    "relationships": [],
                },
            },
            "old_removed_chunk": {
                "fingerprint": "old-fp",
                "result": {
                    "status": "success",
                    "chunk_id": "old_removed_chunk",
                    "source": "old.pdf",
                    "page": 1,
                    "entities": [{"name": "Stale Entity", "type": "OTHER"}],
                    "relationships": [],
                },
            },
        },
    }
    cache_path.write_text(json.dumps(stale_cache), encoding="utf-8")
    monkeypatch.setattr(extractor, "client", FakeClient("{}"))

    summary = extractor.run_bulk_extraction(
        model="test-model",
        chunks_path=chunks_path,
        output_path=cache_path,
    )

    assert summary == {"total": 1, "successful": 1, "failed": 0, "cached": 1}
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert list(saved["results"]) == ["doc_p1_c0"]


def test_run_bulk_extraction_preserves_source_chunk_excluded_by_structure_filter(
    tmp_path, monkeypatch
):
    """Historical cached entries still present in chunks.json must survive extraction runs."""
    chunks_path = tmp_path / "chunks.json"
    cache_path = tmp_path / "extractions.json"

    body_chunk = {
        "chunk_id": "doc_p1_c0",
        "source": "doc.pdf",
        "page": 1,
        "text": "The pump supplies hydraulic fluid to the actuator.",
    }
    references_tail_chunk = {
        "chunk_id": "doc_p2_c1",
        "source": "doc.pdf",
        "page": 2,
        "text": "REFERENCES 1. Smith, A. Hydraulic Manual.",
    }
    post_references_chunk = {
        "chunk_id": "doc_p3_c2",
        "source": "doc.pdf",
        "page": 3,
        "text": "REPORT DOCUMENTATION PAGE for historical technical memorandum.",
    }
    chunks_path.write_text(
        json.dumps([body_chunk, references_tail_chunk, post_references_chunk]),
        encoding="utf-8",
    )

    body_fp = extractor.get_chunk_fingerprint(body_chunk, "test-model")
    cache_payload = {
        "format_version": 1,
        "results": {
            "doc_p1_c0": {
                "fingerprint": body_fp,
                "result": {
                    "status": "success",
                    "chunk_id": "doc_p1_c0",
                    "source": "doc.pdf",
                    "page": 1,
                    "entities": [{"name": "Pump", "type": "TECHNOLOGY"}],
                    "relationships": [],
                },
            },
            "doc_p3_c2": {
                "fingerprint": "legacy-fp",
                "result": {
                    "status": "success",
                    "chunk_id": "doc_p3_c2",
                    "source": "doc.pdf",
                    "page": 3,
                    "entities": [{"name": "Technical Memorandum", "type": "DOCUMENT"}],
                    "relationships": [],
                },
            },
            "stale_removed_chunk": {
                "fingerprint": "stale-fp",
                "result": {
                    "status": "success",
                    "chunk_id": "stale_removed_chunk",
                    "source": "removed.pdf",
                    "page": 1,
                    "entities": [{"name": "Stale Entity", "type": "OTHER"}],
                    "relationships": [],
                },
            },
        },
    }
    cache_path.write_text(json.dumps(cache_payload), encoding="utf-8")

    fake_client = FakeClient("{}")
    monkeypatch.setattr(extractor, "client", fake_client)

    summary = extractor.run_bulk_extraction(
        model="test-model",
        chunks_path=chunks_path,
        output_path=cache_path,
    )

    # Zero API calls triggered; body chunk cached, post-references chunk preserved, stale chunk pruned.
    assert fake_client.models.calls == []
    assert summary == {"total": 1, "successful": 1, "failed": 0, "cached": 1}

    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert "doc_p1_c0" in saved["results"]
    assert "doc_p3_c2" in saved["results"]
    assert "stale_removed_chunk" not in saved["results"]

    # Rebuilding graph using chunks.json retains doc_p3_c2 and excludes stale_removed_chunk.
    import src.graph.builder as builder

    valid_ids = builder.load_chunk_ids(chunks_path)
    graph, diagnostics, successful, _ = builder.build_knowledge_graph(
        saved["results"],
        valid_chunk_ids=valid_ids,
    )
    assert successful == 2
    assert diagnostics["stale_chunks"] == []
    assert "technical memorandum" in graph.nodes
    assert "stale entity" not in graph.nodes