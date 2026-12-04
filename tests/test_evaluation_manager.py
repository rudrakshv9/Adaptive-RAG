
import json

from src.ui.services.evaluation_manager import (
    discover_evaluation_datasets,
    discover_evaluation_results,
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_discovers_shared_rag_evaluation_sets(tmp_path):
    evaluation_dir = tmp_path / "evaluation"

    write_json(
        evaluation_dir / "sample.json",
        {"set_id": "sample", "cases": [{"id": "Q1"}]},
    )
    write_json(
        evaluation_dir / "results" / "old_result.json",
        {"cases": [{"id": "Q1"}]},
    )

    datasets = discover_evaluation_datasets(
        evaluation_dir=evaluation_dir,
        corpora_dir=tmp_path / "corpora",
    )

    assert len(datasets) == 1
    assert datasets[0]["type"] == "rag_evaluation"
    assert datasets[0]["item_count"] == 1


def test_discovers_corpus_specific_benchmarks(tmp_path):
    corpora_dir = tmp_path / "corpora"
    corpus_dir = corpora_dir / "sample"
    evaluation_dir = corpus_dir / "evaluation"

    write_json(
        evaluation_dir / "retrieval_benchmark.json",
        {"questions": [{"id": "Q1"}, {"id": "Q2"}]},
    )
    write_json(
        corpus_dir / "gold_relationships.json",
        {"relationships": [{"source": "A", "target": "B"}]},
    )

    datasets = discover_evaluation_datasets(
        evaluation_dir=tmp_path / "shared",
        corpora_dir=corpora_dir,
    )

    assert len(datasets) == 2
    assert {dataset["type"] for dataset in datasets} == {
        "retrieval_benchmark",
        "relationship_benchmark",
    }
    assert all(dataset["corpus"] == "sample" for dataset in datasets)


def test_discovers_results_separately(tmp_path):
    evaluation_dir = tmp_path / "evaluation"
    results_dir = evaluation_dir / "results"

    write_json(results_dir / "result.json", {"metrics": {}})

    results = discover_evaluation_results(evaluation_dir)

    assert len(results) == 1
    assert results[0]["filename"] == "result.json"
    assert results[0]["valid_json"] is True


def test_invalid_json_is_not_a_dataset(tmp_path):
    evaluation_dir = tmp_path / "evaluation"
    evaluation_dir.mkdir()

    (evaluation_dir / "invalid.json").write_text(
        "{invalid",
        encoding="utf-8",
    )

    assert discover_evaluation_datasets(
        evaluation_dir=evaluation_dir,
        corpora_dir=tmp_path / "corpora",
    ) == []


def test_missing_directories_return_empty_lists(tmp_path):
    assert discover_evaluation_datasets(
        tmp_path / "missing",
        tmp_path / "missing_corpora",
    ) == []

    assert discover_evaluation_results(tmp_path / "missing") == []
