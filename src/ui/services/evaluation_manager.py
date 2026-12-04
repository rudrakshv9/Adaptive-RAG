
"""Discovery and metadata inspection for evaluation datasets and results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.ui.services.corpus_manager import (
    DEFAULT_CORPORA_DIR,
    PROJECT_ROOT,
    discover_corpora,
)


DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _dataset_info(
    path: Path,
    dataset_type: str,
    scope: str,
    corpus_name: str | None = None,
) -> dict[str, Any]:
    data = _read_json(path) or {}

    collection_key = {
        "rag_evaluation": "cases",
        "retrieval_benchmark": "questions",
        "relationship_benchmark": "relationships",
    }[dataset_type]

    collection = data.get(collection_key, [])

    return {
        "name": path.stem,
        "path": path.resolve(),
        "filename": path.name,
        "type": dataset_type,
        "scope": scope,
        "corpus": corpus_name,
        "description": data.get("purpose") or data.get("description", ""),
        "set_id": data.get("set_id"),
        "version": data.get("version"),
        "item_count": len(collection) if isinstance(collection, list) else 0,
        "valid": isinstance(collection, list) and bool(collection),
    }


def discover_evaluation_datasets(
    evaluation_dir: Path | None = None,
    corpora_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover shared and corpus-specific evaluation input datasets."""
    evaluation_dir = Path(evaluation_dir or DEFAULT_EVALUATION_DIR).resolve()
    corpora_dir = Path(corpora_dir or DEFAULT_CORPORA_DIR).resolve()

    datasets: list[dict[str, Any]] = []

    # Shared RAG question sets.
    if evaluation_dir.is_dir():
        for path in sorted(evaluation_dir.glob("*.json")):
            data = _read_json(path)

            if data and isinstance(data.get("cases"), list):
                datasets.append(
                    _dataset_info(path, "rag_evaluation", "shared")
                )

    # Corpus-specific evaluation datasets.
    for corpus in discover_corpora(corpora_dir):
        corpus_name = corpus["name"]
        corpus_root = Path(corpus["path"])

        evaluation_path = corpus_root / "evaluation"

        if evaluation_path.is_dir():
            for path in sorted(evaluation_path.glob("*.json")):
                data = _read_json(path)

                if data and isinstance(data.get("questions"), list):
                    datasets.append(
                        _dataset_info(
                            path,
                            "retrieval_benchmark",
                            "corpus",
                            corpus_name,
                        )
                    )

                elif data and isinstance(data.get("relationships"), list):
                    datasets.append(
                        _dataset_info(
                            path,
                            "relationship_benchmark",
                            "corpus",
                            corpus_name,
                        )
                    )

        # Gold relationship datasets may also live in the corpus root.
        gold_path = corpus_root / "gold_relationships.json"

        if gold_path.is_file():
            data = _read_json(gold_path)

            if data and isinstance(data.get("relationships"), list):
                datasets.append(
                    _dataset_info(
                        gold_path,
                        "relationship_benchmark",
                        "corpus",
                        corpus_name,
                    )
                )

    return datasets


def discover_evaluation_results(
    evaluation_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover historical evaluation outputs separately from input datasets."""
    evaluation_dir = Path(evaluation_dir or DEFAULT_EVALUATION_DIR).resolve()
    results_dir = evaluation_dir / "results"

    if not results_dir.is_dir():
        return []

    results = []

    for path in sorted(
        results_dir.glob("*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    ):
        data = _read_json(path)

        results.append(
            {
                "name": path.stem,
                "path": path.resolve(),
                "filename": path.name,
                "valid_json": data is not None,
                "modified": path.stat().st_mtime,
            }
        )

    return results


def load_evaluation_result(path: Path) -> dict[str, Any] | None:
    """Safely load a saved evaluation result JSON file."""
    return _read_json(Path(path))


def summarize_evaluation_result(path: Path) -> dict[str, Any] | None:
    """Extract normalized display metadata and summary metrics from a result file."""
    resolved = Path(path)
    data = _read_json(resolved)
    if data is None:
        return None

    # Retrieval-only benchmark report format (evaluate_retrieval.py).
    if "adaptive_graphrag" in data and "baseline" in data:
        return {
            "kind": "retrieval_benchmark",
            "name": resolved.stem,
            "path": resolved.resolve(),
            "set_id": data.get("corpus") or resolved.stem,
            "mode": "retrieval_benchmark",
            "question_count": data.get("question_count"),
            "baseline_metrics": data.get("baseline", {}).get("metrics", {}),
            "adaptive_metrics": data.get("adaptive_graphrag", {}).get("metrics", {}),
            "difference": data.get("difference", {}),
            "routes": data.get("adaptive_graphrag", {}).get("routes", {}),
        }

    # Graph relationship evaluation report format (evaluate_extraction.py).
    if all(
        isinstance(value, dict) and "precision" in value and "recall" in value
        for value in data.values()
    ) and data:
        return {
            "kind": "relationship_evaluation",
            "name": resolved.stem,
            "path": resolved.resolve(),
            "set_id": resolved.stem,
            "mode": "relationship_evaluation",
            "versions": data,
        }

    # Full/retrieval-only RAG evaluation report format (evaluate.py).
    return {
        "kind": "rag_evaluation",
        "name": resolved.stem,
        "path": resolved.resolve(),
        "set_id": data.get("set_id") or resolved.stem,
        "mode": data.get("mode") or "unknown",
        "top_k": data.get("top_k"),
        "answer_prompt_version": data.get("answer_prompt_version"),
        "embedding_model": data.get("embedding_model"),
        "summary": data.get("summary", {}),
        "results": data.get("results", []),
    }


def discover_corpus_evaluation_results(
    corpora_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover saved evaluation result files stored inside corpus evaluation folders."""
    base = Path(corpora_dir or DEFAULT_CORPORA_DIR).resolve()
    discovered: list[dict[str, Any]] = []
    for corpus in discover_corpora(base):
        eval_dir = Path(corpus["path"]) / "evaluation"
        if not eval_dir.is_dir():
            continue
        for filename in ("retrieval_evaluation.json", "relationship_evaluation.json"):
            candidate = eval_dir / filename
            if candidate.is_file():
                data = _read_json(candidate)
                discovered.append({
                    "name": f"{corpus['name']}/{candidate.stem}",
                    "corpus": corpus["name"],
                    "path": candidate.resolve(),
                    "filename": candidate.name,
                    "valid_json": data is not None,
                    "modified": candidate.stat().st_mtime,
                })
    return discovered
