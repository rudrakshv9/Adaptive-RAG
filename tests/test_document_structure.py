from src.ingestion.document_structure import (
    find_reference_heading,
    prepare_graph_extraction_chunks,
)


def test_detects_numbered_reference_heading():
    text = "Technical conclusion. REFERENCES 1Hicks, John W., Flight Testing."
    assert find_reference_heading(text) == text.index("REFERENCES")


def test_detects_other_common_reference_headings():
    assert find_reference_heading("BIBLIOGRAPHY\n[1] Smith, A.") == 0
    assert find_reference_heading("WORKS CITED 1. Smith, A.") == 0


def test_splits_mixed_chunk_and_preserves_original():
    original = {
        "chunk_id": "document_p15_c21",
        "source": "document.pdf",
        "page": 15,
        "text": "The payload drag exceeds performance capability. REFERENCES 1Hicks, John W., Flight Testing.",
    }
    result = prepare_graph_extraction_chunks([original])
    assert len(result) == 1
    assert result[0]["text"] == "The payload drag exceeds performance capability."
    assert "REFERENCES" in original["text"]


def test_reference_words_in_technical_prose_are_not_a_boundary():
    chunks = [{
        "chunk_id": "technical-1",
        "source": "document.pdf",
        "page": 3,
        "text": "The controller references inlet pressure and adjusts the bypass doors.",
    }]
    assert find_reference_heading(chunks[0]["text"]) is None
    assert find_reference_heading("REFERENCES are used throughout the technical discussion.") is None
    assert prepare_graph_extraction_chunks(chunks)[0]["text"] == chunks[0]["text"]


def test_excludes_following_reference_chunks_and_cleans_caption_artifacts():
    chunks = [
        {
            "chunk_id": "caption",
            "source": "document.pdf",
            "page": 4,
            "text": "EC91-520-7 FIGURE 1. Diagram of the inlet system. E-25901",
        },
        {
            "chunk_id": "mixed",
            "source": "document.pdf",
            "page": 15,
            "text": "Technical result. REFERENCES 1Hicks, John W., Flight Testing.",
        },
        {
            "chunk_id": "continued-references",
            "source": "document.pdf",
            "page": 16,
            "text": "2. United Technologies, J58 Thrust Upgrade Study.",
        },
    ]
    result = prepare_graph_extraction_chunks(chunks)
    assert [chunk["chunk_id"] for chunk in result] == ["caption", "mixed"]
    assert result[0]["text"] == "Diagram of the inlet system."
    assert result[1]["text"] == "Technical result."
