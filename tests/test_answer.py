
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
