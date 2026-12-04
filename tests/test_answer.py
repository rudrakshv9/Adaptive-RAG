
import json
from types import SimpleNamespace

import pytest

from src.retrieval import answer as answer_module


class FakeModels:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        response_text = self.responses.pop(0)
        return SimpleNamespace(text=response_text)


class FakeClient:
    def __init__(self, responses):
        self.models = FakeModels(responses)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunk_by_id = {
            chunk["chunk_id"]: chunk
            for chunk in chunks
        }

    def retrieve(self, *args, **kwargs):
        raise AssertionError("The supplied retrieval result should be reused.")


def make_retrieval(chunks):
    return {
        "chunks": [
            {
                "chunk_id": chunk["chunk_id"],
                "score": 1.0,
            }
            for chunk in chunks
        ],
        "relationships": [],
    }


def make_response(answer, citations=None):
    return json.dumps({
        "answer": answer,
        "citations": citations or [],
    })


@pytest.fixture(autouse=True)
def isolate_generation(monkeypatch, tmp_path):
    monkeypatch.setattr(
        answer_module,
        "_wait_for_generation_slot",
        lambda: 0.0,
    )
    monkeypatch.setattr(
        answer_module,
        "ANSWER_CACHE_PATH",
        tmp_path / "answer_cache.json",
    )


@pytest.fixture
def evidence():
    return {
        "chunk_id": "chunk-001",
        "source": "manual.pdf",
        "page": 2,
        "text": (
            "The accumulator contains a gas precharge separated from "
            "hydraulic fluid by a bladder or piston. During a pressure "
            "increase, fluid enters the accumulator and compresses the gas. "
            "When demand exceeds pump delivery, compressed gas forces "
            "stored fluid back into the pressure circuit."
        ),
    }


def run_answer(question, evidence, client, **kwargs):
    chunks = [evidence] if evidence else []
    retriever = FakeRetriever(chunks)

    return answer_module.answer_question(
        question,
        client=client,
        retriever=retriever,
        retrieval_result=make_retrieval(chunks),
        context_top_k=5,
        use_cache=False,
        **kwargs,
    )


def test_generates_answer_with_valid_citation(evidence):
    client = FakeClient([
        make_response(
            "The accumulator stores energy using compressed gas [C1].",
            ["C1"],
        )
    ])

    result = run_answer(
        "How does the accumulator work?",
        evidence,
        client,
    )

    assert "compressed gas" in result["answer"]
    assert "manual.pdf" in result["answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["label"] == "C1"
    assert result["citations"][0]["chunk_id"] == "chunk-001"
    assert result["timings"]["generation_attempts"] == 1
    assert result["timings"]["cache_hit"] is False


def test_rejects_answer_without_valid_citation(evidence):
    client = FakeClient([
        make_response(
            "The accumulator stores energy.",
            ["C99"],
        )
    ])

    with pytest.raises(
        ValueError,
        match="without a valid evidence citation",
    ):
        run_answer(
            "How does the accumulator work?",
            evidence,
            client,
        )


def test_abstention_returns_no_citations(evidence):
    expected = "The supplied evidence is insufficient to answer this question."

    client = FakeClient([
        make_response(expected)
    ])

    result = run_answer(
        "What is the maximum operating temperature of the system?",
        evidence,
        client,
    )

    assert result["answer"] == expected
    assert result["citations"] == []


def test_empty_retrieval_abstains_without_generation():
    client = FakeClient([])

    result = run_answer(
        "What does the document say?",
        None,
        client,
    )

    assert result["citations"] == []
    assert "could not find supporting passages" in result["answer"]
    assert result["timings"]["generation_attempts"] == 0
    assert client.models.calls == []


def test_prompt_contains_scope_and_abstention_rules(evidence):
    client = FakeClient([
        make_response(
            "The supplied evidence is insufficient to answer this question."
        )
    ])

    run_answer(
        "What is the maximum operating temperature of the system?",
        evidence,
        client,
    )

    prompt = client.models.calls[0]["contents"]

    assert "Match the exact scope and property" in prompt
    assert "individual component" in prompt
    assert "non-equivalent value" in prompt
    assert "The supplied evidence is insufficient to answer this question." in prompt


def test_answer_cache_avoids_second_generation(evidence):
    client = FakeClient([
        make_response(
            "The accumulator uses compressed gas [C1].",
            ["C1"],
        )
    ])

    chunks = [evidence]
    retriever = FakeRetriever(chunks)
    retrieval_result = make_retrieval(chunks)

    def ask():
        return answer_module.answer_question(
            "How does the accumulator work?",
            client=client,
            retriever=retriever,
            retrieval_result=retrieval_result,
            context_top_k=5,
            use_cache=True,
        )

    first = ask()
    second = ask()

    assert first["answer"] == second["answer"]
    assert first["citations"] == second["citations"]

    assert first["timings"]["cache_hit"] is False
    assert second["timings"]["cache_hit"] is True

    assert first["timings"]["generation_attempts"] == 1
    assert second["timings"]["generation_attempts"] == 0

    assert len(client.models.calls) == 1


def test_cache_key_changes_when_prompt_version_changes(monkeypatch):
    prompt = "Test prompt"

    original_key = answer_module._answer_cache_key(
        prompt,
        "test-model",
    )

    monkeypatch.setattr(
        answer_module,
        "ANSWER_PROMPT_VERSION",
        answer_module.ANSWER_PROMPT_VERSION + 1,
    )

    updated_key = answer_module._answer_cache_key(
        prompt,
        "test-model",
    )

    assert original_key != updated_key


def test_invalid_question_is_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        answer_module.answer_question("   ", client=object())


def test_invalid_context_top_k_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        answer_module.answer_question(
            "A question",
            context_top_k=0,
            client=object(),
        )


def test_answer_cache_is_isolated_per_corpus(tmp_path, evidence):
    corpus_a = tmp_path / "corpus_a"
    corpus_b = tmp_path / "corpus_b"
    corpus_a.mkdir()
    corpus_b.mkdir()
    chunks_a = corpus_a / "chunks.json"
    chunks_b = corpus_b / "chunks.json"
    chunks_a.write_text("[]", encoding="utf-8")
    chunks_b.write_text("[]", encoding="utf-8")

    retriever_a = FakeRetriever([evidence])
    retriever_a.chunks_path = chunks_a
    retriever_b = FakeRetriever([evidence])
    retriever_b.chunks_path = chunks_b

    client_a = FakeClient([
        make_response("Corpus A answer [C1].", ["C1"]),
    ])
    client_b = FakeClient([
        make_response("Corpus B answer [C1].", ["C1"]),
    ])

    res_a = answer_module.answer_question(
        "How does the accumulator work?",
        client=client_a,
        retriever=retriever_a,
        retrieval_result=make_retrieval([evidence]),
        context_top_k=5,
        use_cache=True,
    )
    res_b = answer_module.answer_question(
        "How does the accumulator work?",
        client=client_b,
        retriever=retriever_b,
        retrieval_result=make_retrieval([evidence]),
        context_top_k=5,
        use_cache=True,
    )

    assert (corpus_a / "answer_cache.json").is_file()
    assert (corpus_b / "answer_cache.json").is_file()
    assert res_a["timings"]["cache_hit"] is False
    assert res_b["timings"]["cache_hit"] is False
    assert "Corpus A answer" in res_a["answer"]
    assert "Corpus B answer" in res_b["answer"]

    # Second query on corpus A hits only corpus A's cache.
    res_a2 = answer_module.answer_question(
        "How does the accumulator work?",
        client=client_a,
        retriever=retriever_a,
        retrieval_result=make_retrieval([evidence]),
        context_top_k=5,
        use_cache=True,
    )
    assert res_a2["timings"]["cache_hit"] is True
    assert res_a2["answer"] == res_a["answer"]


def test_streamed_output_matches_final_and_cached_answer(evidence):
    class StreamingModels:
        def __init__(self, chunks):
            self.chunks = chunks
            self.stream_calls = 0

        def generate_content_stream(self, **kwargs):
            self.stream_calls += 1
            for part in self.chunks:
                yield SimpleNamespace(text=part)

    payload = json.dumps({
        "answer": "The accumulator [50 Hz] stores fluid [C1].",
        "citations": ["C1"],
    })
    # Split mid-JSON key and mid-citation marker "[C1]".
    split_points = [10, 25, payload.index("[C1]") + 2, len(payload)]
    parts = []
    prev = 0
    for idx in split_points:
        parts.append(payload[prev:idx])
        prev = idx

    client = SimpleNamespace(models=StreamingModels(parts))
    retriever = FakeRetriever([evidence])
    retrieval = make_retrieval([evidence])
    retrieval["relationships"] = [
        {
            "source": "Regulator",
            "relation": "CONTROLS",
            "target": "Pressure",
            "descriptions": ["Maintains pressure"],
            "evidence": [{"chunk_id": "chunk-001"}],
        }
    ]

    streamed = []
    result = answer_module.answer_question(
        "How does the accumulator work?",
        client=client,
        retriever=retriever,
        retrieval_result=retrieval,
        context_top_k=5,
        stream_callback=streamed.append,
        use_cache=True,
    )

    assert "".join(streamed) == result["answer"]
    assert "[manual.pdf, p. 2]" in result["answer"]
    assert "chunk-001" not in result["answer"]
    assert result["citations"][0]["chunk_id"] == "chunk-001"
    assert "[50 Hz]" in result["answer"]
    assert "[C1]" not in result["answer"]
    assert "Regulator controls Pressure" in result["answer"]

    cached_streamed = []
    cached_result = answer_module.answer_question(
        "How does the accumulator work?",
        client=client,
        retriever=retriever,
        retrieval_result=retrieval,
        context_top_k=5,
        stream_callback=cached_streamed.append,
        use_cache=True,
    )
    assert client.models.stream_calls == 1
    assert cached_result["timings"]["cache_hit"] is True
    assert "".join(cached_streamed) == cached_result["answer"] == result["answer"]
    assert "chunk-001" not in cached_result["answer"]


def test_multiple_citations_hide_chunk_ids_and_deduplicate_same_page():
    chunks = [
        {"chunk_id": "SR-71.pdf_p6_c5", "source": "SR-71.pdf", "page": 6, "text": "Dimensions and bays."},
        {"chunk_id": "SR-71.pdf_p6_c6", "source": "SR-71.pdf", "page": 6, "text": "External payload bays."},
        {"chunk_id": "SR-71.pdf_p16_c22", "source": "SR-71.pdf", "page": 16, "text": "Research launch platform."},
        {"chunk_id": "SR-71.pdf_p3_c1", "source": "SR-71.pdf", "page": 3, "text": "High Mach conditions."},
    ]
    client = FakeClient([
        make_response(
            "Length is 107 ft [C1, C2]. Launch platform use [C3, C4].",
            ["C1", "C2", "C3", "C4"],
        )
    ])
    retriever = FakeRetriever(chunks)
    result = answer_module.answer_question(
        "What is SR-71?",
        client=client,
        retriever=retriever,
        retrieval_result=make_retrieval(chunks),
        context_top_k=5,
        use_cache=False,
    )

    assert result["answer"] == (
        "Length is 107 ft [SR-71.pdf, p. 6]. "
        "Launch platform use [SR-71.pdf, p. 16; SR-71.pdf, p. 3]."
    )
    for cid in ("SR-71.pdf_p6_c5", "SR-71.pdf_p6_c6", "SR-71.pdf_p16_c22", "SR-71.pdf_p3_c1"):
        assert cid not in result["answer"]
    assert [c["chunk_id"] for c in result["citations"]] == [
        "SR-71.pdf_p6_c5",
        "SR-71.pdf_p6_c6",
        "SR-71.pdf_p16_c22",
        "SR-71.pdf_p3_c1",
    ]


def test_cached_legacy_answer_strips_chunk_ids_at_presentation_time(tmp_path):
    legacy_chunk = {"chunk_id": "SR-71.pdf_p6_c5", "source": "SR-71.pdf", "page": 6, "text": "SR-71 specs."}
    retriever = FakeRetriever([legacy_chunk])
    retrieval = make_retrieval([legacy_chunk])

    # Pre-seed a legacy cached response containing inline chunk IDs on disk.
    client = FakeClient([make_response("The aircraft [Mach 3.2] is 107 ft [C1].", ["C1"])])
    seeded = answer_module.answer_question(
        "What is SR-71?",
        client=client,
        retriever=retriever,
        retrieval_result=retrieval,
        context_top_k=5,
        use_cache=True,
    )
    cache_file = tmp_path / "answer_cache.json"
    cache_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    for entry in cache_payload["entries"].values():
        entry["answer"] = "The aircraft [Mach 3.2] is 107 ft [SR-71.pdf, p. 6, SR-71.pdf_p6_c5]."
    cache_file.write_text(json.dumps(cache_payload), encoding="utf-8")

    streamed = []
    cached = answer_module.answer_question(
        "What is SR-71?",
        client=FakeClient([]),
        retriever=retriever,
        retrieval_result=retrieval,
        context_top_k=5,
        stream_callback=streamed.append,
        use_cache=True,
    )

    assert cached["timings"]["cache_hit"] is True
    assert cached["answer"] == "The aircraft [Mach 3.2] is 107 ft [SR-71.pdf, p. 6]."
    assert "".join(streamed) == cached["answer"]
    assert "SR-71.pdf_p6_c5" not in cached["answer"]
    assert "[Mach 3.2]" in cached["answer"]
    assert cached["citations"][0]["chunk_id"] == "SR-71.pdf_p6_c5"
    assert seeded["citations"][0]["chunk_id"] == "SR-71.pdf_p6_c5"


def test_semicolon_citation_markers_and_retrieval_chunk_cleanup():
    chunks = [
        {"chunk_id": "SR-71.pdf_p6_c5", "source": "SR-71.pdf", "page": 6, "text": "Bays underneath."},
        {"chunk_id": "SR-71.pdf_p16_c22", "source": "SR-71.pdf", "page": 16, "text": "Launch platform."},
    ]

    class _SemicolonModels:
        def generate_content_stream(self, **kwargs):
            payload = json.dumps({
                "answer": "Payload bays [C1; C2].",
                "citations": ["C1", "C2"],
            })
            yield SimpleNamespace(text=payload[:20])
            yield SimpleNamespace(text=payload[20:])

    streamed = []
    client = SimpleNamespace(models=_SemicolonModels())
    result = answer_module.answer_question(
        "Describe payload bays.",
        client=client,
        retriever=FakeRetriever(chunks),
        retrieval_result=make_retrieval(chunks),
        context_top_k=5,
        stream_callback=streamed.append,
        use_cache=False,
    )
    assert result["answer"] == "Payload bays [SR-71.pdf, p. 6; SR-71.pdf, p. 16]."
    assert "".join(streamed) == result["answer"]
    assert "C1" not in result["answer"] and "C2" not in result["answer"]

    # Also verifies presentation formatter strips all inline citations while keeping backend result intact.
    cleaned = answer_module.format_answer_for_display(
        "Specs [C1] and details [SR-71.pdf, p. 16, SR-71.pdf_p16_c22].",
        citations=[{"label": "C1", "source": "SR-71.pdf", "page": 6, "chunk_id": "SR-71.pdf_p6_c5"}],
        retrieval_chunks=chunks,
    )
    assert cleaned == "Specs and details."


def test_format_answer_for_display_strips_all_inline_citations_and_preserves_technical_text():
    raw = (
        "The SR-71 is an aircraft (with models including the SR-71A and SR-71B) that has a "
        "length of 107 ft 5 in, a width of 55 ft 7 in, a minimum distance between tails of 22 ft 9 in, "
        "and several payload storage bays accessible from underneath the aircraft [SR-71.pdf, p. 6]. "
        "It can be structurally modified to carry large external payloads [SR-71.pdf, p. 6, SR-71.pdf_p6_c5], "
        "and has been evaluated for use as a launch platform for high-speed research vehicles and for "
        "carrying captive experimental packages to high altitude and Mach number conditions "
        "[SR-71.pdf, p. 16; SR-71.pdf, p. 3] at [Mach 3.2] and [50 Hz]."
    )
    expected = (
        "The SR-71 is an aircraft (with models including the SR-71A and SR-71B) that has a "
        "length of 107 ft 5 in, a width of 55 ft 7 in, a minimum distance between tails of 22 ft 9 in, "
        "and several payload storage bays accessible from underneath the aircraft. "
        "It can be structurally modified to carry large external payloads, "
        "and has been evaluated for use as a launch platform for high-speed research vehicles and for "
        "carrying captive experimental packages to high altitude and Mach number conditions "
        "at [Mach 3.2] and [50 Hz]."
    )
    assert answer_module.format_answer_for_display(raw) == expected

    # Label-only, multi-label, mid-sentence spacing, and page boundary checks (e.g. p. 1 vs p. 12).
    assert answer_module.format_answer_for_display(
        "Labels [C1], [C1, C2], [C1; C2] vanish [manual.pdf, p. 12] cleanly [C1], [C2].",
        citations=[{"label": "C1", "source": "manual.pdf", "page": 1, "chunk_id": "chunk-001"}],
    ) == "Labels vanish cleanly."

    # Streaming mode holds back incomplete trailing brackets until closed.
    partial = answer_module.format_answer_for_display(
        "The aircraft reaches [Mach 3.2] underneath [SR-71.pdf, p. ",
        streaming=True,
    )
    assert partial == "The aircraft reaches [Mach 3.2] underneath"

    # Mixed ordinary + citation brackets keep ordinary content.
    assert answer_module.format_answer_for_display("Carrier [50 Hz; manual.pdf, p. 2].") == "Carrier [50 Hz]."
