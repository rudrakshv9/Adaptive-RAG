
import json

import pytest

from src.ui.services.corpus_manager import (
    create_corpus,
    discover_corpora,
    get_corpus_info,
    get_corpus_paths,
)


def test_discover_corpora_returns_empty_for_missing_directory(tmp_path):
    assert discover_corpora(tmp_path / "missing") == []


def test_create_corpus_creates_directory_and_resolves_paths(tmp_path):
    paths = create_corpus("test_corpus", tmp_path)

    assert paths.root.is_dir()
    assert paths.root == (tmp_path / "test_corpus").resolve()
    assert paths.chunks == paths.root / "chunks.json"
    assert paths.knowledge_graph == paths.root / "knowledge_graph.json"
    assert paths.evaluation == paths.root / "evaluation"


def test_discover_corpora_reads_manifest_and_artifacts(tmp_path):
    corpus_dir = tmp_path / "sample"
    corpus_dir.mkdir()

    manifest = {
        "format_version": 1,
        "corpus_id": "sample",
        "document_count": 3,
        "chunk_count": 42,
    }

    (corpus_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    (corpus_dir / "chunks.json").write_text("[]", encoding="utf-8")
    (corpus_dir / "page_quality_report.json").write_text(
        "{}",
        encoding="utf-8",
    )

    corpora = discover_corpora(tmp_path)

    assert len(corpora) == 1

    corpus = corpora[0]
    assert corpus["name"] == "sample"
    assert corpus["document_count"] == 3
    assert corpus["chunk_count"] == 42
    assert corpus["has_chunks"] is True
    assert corpus["has_quality_report"] is True
    assert corpus["has_graph"] is False
    assert corpus["has_vector_index"] is False


def test_discover_corpora_supports_incomplete_corpus(tmp_path):
    corpus_dir = tmp_path / "incomplete"
    corpus_dir.mkdir()

    (corpus_dir / "page_quality_report.json").write_text(
        "{}",
        encoding="utf-8",
    )

    corpus = discover_corpora(tmp_path)[0]

    assert corpus["manifest"] is None
    assert corpus["document_count"] is None
    assert corpus["chunk_count"] is None
    assert corpus["has_quality_report"] is True
    assert corpus["has_chunks"] is False


def test_discover_corpora_detects_versioned_artifacts(tmp_path):
    corpus_dir = tmp_path / "versioned"
    corpus_dir.mkdir()

    for filename in (
        "graph_extractions_v2.json",
        "graph_extractions_v3.json",
        "knowledge_graph_v3.json",
        "knowledge_graph_v3.graphml",
    ):
        (corpus_dir / filename).write_text("{}", encoding="utf-8")

    corpus = discover_corpora(tmp_path)[0]

    assert corpus["extraction_versions"] == [
        "graph_extractions_v2.json",
        "graph_extractions_v3.json",
    ]
    assert corpus["graph_versions"] == ["knowledge_graph_v3.json"]
    assert corpus["has_graph"] is True


def test_get_corpus_info_returns_matching_corpus(tmp_path):
    create_corpus("first", tmp_path)
    create_corpus("second", tmp_path)

    corpus = get_corpus_info("second", tmp_path)

    assert corpus["name"] == "second"


def test_get_corpus_info_raises_for_unknown_corpus(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_corpus_info("missing", tmp_path)


@pytest.mark.parametrize(
    "name",
    [
        "../outside",
        "nested/corpus",
        "nested\\corpus",
        "",
        ".",
        "..",
    ],
)
def test_get_corpus_paths_rejects_unsafe_names(tmp_path, name):
    with pytest.raises(ValueError):
        get_corpus_paths(name, tmp_path)
