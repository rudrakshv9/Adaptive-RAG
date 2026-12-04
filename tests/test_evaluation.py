import json
from types import SimpleNamespace

from src.retrieval import evaluate, evaluate_retrieval


class _FakeEvalRetriever:
    model = "fake-embed"

    def __init__(self, chunks):
        self.chunks = chunks
        self.chunk_by_id = {c["chunk_id"]: c for c in chunks}
        self.entries = {
            c["chunk_id"]: {"embedding": [1.0, 0.0]}
            for c in chunks
        }

    def _query_vector(self, query):
        return [1.0, 0.0]

    def retrieve(self, query, vector_top_k=12, graph_top_k=5, final_top_k=8):
        selected = self.chunks[:final_top_k]
        return {
            "query": query,
            "routing": {
                "selected_route": "vector_first",
                "fallback_triggered": False,
            },
            "chunks": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "score": 0.9,
                    "retrieved_by": ["vector"],
                }
                for chunk in selected
            ],
            "source_balanced_chunk_ids": [],
            "relationships": [],
        }


class _FakeEvalClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.models = self

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.responses.pop(0))


def test_run_evaluation_reusable_function_and_top_k(tmp_path, monkeypatch):
    from src.retrieval import answer as answer_module

    monkeypatch.setattr(answer_module, "_wait_for_generation_slot", lambda: 0.0)
    monkeypatch.setattr(
        answer_module, "ANSWER_CACHE_PATH", tmp_path / "answer_cache.json"
    )

    chunks = [
        {"chunk_id": f"c{i}", "source": "doc.pdf", "page": i, "text": f"Fact {i}."}
        for i in range(1, 6)
    ]
    eval_set = {
        "set_id": "unit_eval",
        "cases": [
            {
                "id": "q1",
                "category": "fact_lookup",
                "question": "What is fact 1?",
                "answerable": True,
                "expected_facts": ["Fact 1"],
                "relevant_chunk_ids": ["c1"],
            },
            {
                "id": "q2",
                "category": "unanswerable",
                "question": "What is unknown?",
                "answerable": False,
                "relevant_chunk_ids": [],
            },
        ],
    }
    set_path = tmp_path / "eval_set.json"
    set_path.write_text(json.dumps(eval_set), encoding="utf-8")
    output_path = tmp_path / "out.json"

    client = _FakeEvalClient([
        json.dumps({"answer": "Fact 1 is stated [C1].", "citations": ["C1"]}),
        json.dumps({
            "answer": "The supplied evidence is insufficient to answer this question.",
            "citations": [],
        }),
    ])
    retriever = _FakeEvalRetriever(chunks)
    progress_events = []

    report = evaluate.run_evaluation(
        set_path=set_path,
        top_k=3,
        retrieval_only=False,
        output_path=output_path,
        client=client,
        retriever=retriever,
        progress_callback=lambda n, t, msg: progress_events.append((n, t, msg)),
    )

    assert output_path.is_file()
    assert report["set_id"] == "unit_eval"
    assert report["top_k"] == 3
    assert report["summary"]["case_count"] == 2
    assert report["summary"]["citation_hit_rate"] == 1.0
    assert report["summary"]["abstention_accuracy"] == 1.0
    assert report["results"][0]["context_chunk_count"] == 3
    assert len(progress_events) == 2


def test_run_retrieval_evaluation_reusable_function(tmp_path):
    chunks = [
        {"chunk_id": "c1", "source": "doc.pdf", "page": 1, "text": "Alpha."},
        {"chunk_id": "c2", "source": "doc.pdf", "page": 2, "text": "Beta."},
    ]
    benchmark = {
        "corpus": "unit_corpus",
        "questions": [
            {
                "id": "Q01",
                "question": "What is alpha?",
                "relevant_chunk_ids": ["c1"],
            }
        ],
    }
    benchmark_path = tmp_path / "retrieval_benchmark.json"
    benchmark_path.write_text(json.dumps(benchmark), encoding="utf-8")
    output_path = tmp_path / "retrieval_evaluation.json"

    retriever = _FakeEvalRetriever(chunks)
    progress_events = []

    report = evaluate_retrieval.run_retrieval_evaluation(
        benchmark_path=benchmark_path,
        top_k=2,
        output_path=output_path,
        retriever=retriever,
        progress_callback=lambda *args: progress_events.append(args),
    )

    assert output_path.is_file()
    assert report["question_count"] == 1
    assert report["adaptive_graphrag"]["metrics"]["hit_rate@1"] == 1.0
    assert report["adaptive_graphrag"]["routes"] == {"vector_first": 1}
    assert len(progress_events) == 1
