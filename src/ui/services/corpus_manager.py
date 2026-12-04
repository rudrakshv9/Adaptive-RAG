"""Corpus discovery, metadata inspection, and safe artifact path resolution."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.ui.config import LEGACY_CORPUS_ID, LEGACY_CORPUS_LABEL


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPORA_DIR = PROJECT_ROOT / "data" / "corpora"
DEFAULT_LEGACY_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_LEGACY_DOCS_DIR = PROJECT_ROOT / "data" / "documents"

# Artifacts shared by the pipeline stages.
STANDARD_ARTIFACTS = (
    "chunks.json",
    "manifest.json",
    "page_quality_report.json",
    "graph_extractions.json",
    "graph_extraction_chunks.json",
    "knowledge_graph.json",
    "knowledge_graph.graphml",
    "vector_index.json",
    "answer_cache.json",
    "entity_corrections.json",
)

ALTERNATE_EXTRACTION_FILENAME = "extractions.json"

SAFE_CORPUS_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class CorpusPaths:
    """All standard artifact paths belonging to one corpus."""

    root: Path
    documents: Path
    chunks: Path
    manifest: Path
    page_quality_report: Path
    graph_extractions: Path
    graph_extraction_chunks: Path
    knowledge_graph: Path
    knowledge_graph_graphml: Path
    vector_index: Path
    answer_cache: Path
    entity_corrections: Path
    evaluation: Path


def _corpora_root(corpora_dir: Path | None = None) -> Path:
    """Return the resolved corpus storage directory."""
    return Path(corpora_dir or DEFAULT_CORPORA_DIR).resolve()


def _legacy_root(legacy_dir: Path | None = None) -> Path:
    """Return the resolved legacy SR-71 processed directory."""
    return Path(legacy_dir or DEFAULT_LEGACY_DIR).resolve()


def _validate_corpus_name(name: str) -> str:
    """Reject names that could escape the corpus storage directory."""
    name = name.strip()

    if not SAFE_CORPUS_NAME.fullmatch(name):
        raise ValueError(
            "Invalid corpus name. Use letters, numbers, dots, "
            "underscores, or hyphens; the name must start with a letter or number."
        )

    return name


def get_corpus_paths(
    corpus_name: str,
    corpora_dir: Path | None = None,
) -> CorpusPaths:
    """Resolve standard artifact paths for a corpus without creating files."""
    name = _validate_corpus_name(corpus_name)
    base = _corpora_root(corpora_dir)
    root = (base / name).resolve()

    # Also protects against a corpus directory that is a symlink outside base.
    if not root.is_relative_to(base):
        raise ValueError("Corpus path must remain inside the corpus storage directory.")

    return CorpusPaths(
        root=root,
        documents=root / "source_documents",
        chunks=root / "chunks.json",
        manifest=root / "manifest.json",
        page_quality_report=root / "page_quality_report.json",
        graph_extractions=root / "graph_extractions.json",
        graph_extraction_chunks=root / "graph_extraction_chunks.json",
        knowledge_graph=root / "knowledge_graph.json",
        knowledge_graph_graphml=root / "knowledge_graph.graphml",
        vector_index=root / "vector_index.json",
        answer_cache=root / "answer_cache.json",
        entity_corrections=root / "entity_corrections.json",
        evaluation=root / "evaluation",
    )


def resolve_corpus_paths(
    corpus_id: str,
    corpora_dir: Path | None = None,
    *,
    legacy_dir: Path | None = None,
) -> CorpusPaths:
    """Resolve artifact paths for either a named corpus or the legacy SR-71 workspace."""
    if corpus_id == LEGACY_CORPUS_ID:
        root = _legacy_root(legacy_dir)
        return CorpusPaths(
            root=root,
            documents=DEFAULT_LEGACY_DOCS_DIR,
            chunks=root / "chunks.json",
            manifest=root / "manifest.json",
            page_quality_report=root / "page_quality_report.json",
            graph_extractions=root / ALTERNATE_EXTRACTION_FILENAME,
            graph_extraction_chunks=root / "graph_extraction_chunks.json",
            knowledge_graph=root / "knowledge_graph.json",
            knowledge_graph_graphml=root / "knowledge_graph.graphml",
            vector_index=root / "vector_index.json",
            answer_cache=root / "answer_cache.json",
            entity_corrections=root / "entity_corrections.json",
            evaluation=PROJECT_ROOT / "data" / "evaluation",
        )
    return get_corpus_paths(corpus_id, corpora_dir)


def resolve_extractions_path(paths: CorpusPaths) -> Path:
    """Return the active extraction cache path, honoring legacy/alternate filenames."""
    if paths.graph_extractions.is_file():
        return paths.graph_extractions
    alternate = paths.root / ALTERNATE_EXTRACTION_FILENAME
    if alternate.is_file():
        return alternate
    return paths.graph_extractions


def ensure_workspace_directories(
    corpora_dir: Path | None = None,
    evaluation_dir: Path | None = None,
) -> None:
    """Create base data directories required on a fresh installation without seeding sample data."""
    _corpora_root(corpora_dir).mkdir(parents=True, exist_ok=True)
    eval_base = Path(evaluation_dir or (PROJECT_ROOT / "data" / "evaluation")).resolve()
    (eval_base / "results").mkdir(parents=True, exist_ok=True)


def create_corpus(
    corpus_name: str,
    corpora_dir: Path | None = None,
) -> CorpusPaths:
    """Create an empty corpus directory and return its artifact paths."""
    paths = get_corpus_paths(corpus_name, corpora_dir)
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.documents.mkdir(parents=True, exist_ok=True)
    return paths


def read_corpus_json(path: Path) -> Any | None:
    """Read a JSON artifact safely; return None if absent or invalid."""
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def _read_manifest(path: Path) -> dict[str, Any] | None:
    """Read a manifest safely; return None if absent or invalid."""
    data = read_corpus_json(path)
    return data if isinstance(data, dict) else None


def _summarize_corpus_directory(
    corpus_id: str,
    paths: CorpusPaths,
    *,
    display_name: str | None = None,
    is_legacy: bool = False,
) -> dict[str, Any]:
    artifacts = {
        filename: (paths.root / filename).is_file()
        for filename in STANDARD_ARTIFACTS
    }
    alternate_extractions = paths.root / ALTERNATE_EXTRACTION_FILENAME
    extractions_path = resolve_extractions_path(paths)
    has_extractions = extractions_path.is_file()

    # Preserve versioned experimental extraction and graph artifacts.
    extraction_versions = sorted(
        path.name
        for path in paths.root.glob("graph_extractions_*.json")
        if path.is_file()
    )
    graph_versions = sorted(
        path.name
        for path in paths.root.glob("knowledge_graph_*.json")
        if path.is_file()
    )

    manifest = _read_manifest(paths.manifest)
    document_count = manifest.get("document_count") if manifest else None
    chunk_count = manifest.get("chunk_count") if manifest else None

    if is_legacy and manifest is None and paths.chunks.is_file():
        chunks = read_corpus_json(paths.chunks)
        if isinstance(chunks, list):
            chunk_count = len(chunks)
            document_count = len(
                {c.get("source") for c in chunks if isinstance(c, dict) and c.get("source")}
            )

    artifact_sizes = {
        filename: (paths.root / filename).stat().st_size
        for filename in (*STANDARD_ARTIFACTS, ALTERNATE_EXTRACTION_FILENAME)
        if (paths.root / filename).is_file()
    }

    return {
        "name": corpus_id,
        "display_name": display_name or corpus_id,
        "is_legacy": is_legacy,
        "path": paths.root,
        "manifest": manifest,
        "document_count": document_count,
        "chunk_count": chunk_count,
        "artifacts": artifacts,
        "artifact_sizes": artifact_sizes,
        "extractions_path": extractions_path if has_extractions else None,
        "has_extractions": has_extractions or alternate_extractions.is_file(),
        "extraction_versions": extraction_versions,
        "graph_versions": graph_versions,
        "has_chunks": artifacts["chunks.json"],
        "has_graph": (
            artifacts["knowledge_graph.json"]
            or artifacts["knowledge_graph.graphml"]
            or bool(graph_versions)
        ),
        "has_vector_index": artifacts["vector_index.json"],
        "has_quality_report": artifacts["page_quality_report.json"],
        "has_answer_cache": artifacts["answer_cache.json"],
    }


def _legacy_has_artifacts(legacy_paths: CorpusPaths) -> bool:
    return any(
        path.is_file()
        for path in (
            legacy_paths.chunks,
            legacy_paths.vector_index,
            legacy_paths.knowledge_graph,
            legacy_paths.knowledge_graph_graphml,
            resolve_extractions_path(legacy_paths),
        )
    )


def discover_corpora(
    corpora_dir: Path | None = None,
    *,
    include_legacy: bool = False,
    legacy_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover corpus directories and summarize their available artifacts."""
    base = _corpora_root(corpora_dir)
    corpora: list[dict[str, Any]] = []

    if base.is_dir():
        for directory in sorted(base.iterdir(), key=lambda item: item.name.casefold()):
            if not directory.is_dir():
                continue

            try:
                paths = get_corpus_paths(directory.name, base)
            except ValueError:
                continue

            corpora.append(_summarize_corpus_directory(directory.name, paths))

    if include_legacy:
        legacy_paths = resolve_corpus_paths(LEGACY_CORPUS_ID, legacy_dir=legacy_dir)
        if legacy_paths.root.is_dir() and _legacy_has_artifacts(legacy_paths):
            corpora.append(
                _summarize_corpus_directory(
                    LEGACY_CORPUS_ID,
                    legacy_paths,
                    display_name=LEGACY_CORPUS_LABEL,
                    is_legacy=True,
                )
            )

    return corpora


def get_corpus_info(
    corpus_name: str,
    corpora_dir: Path | None = None,
    *,
    include_legacy: bool = False,
    legacy_dir: Path | None = None,
) -> dict[str, Any]:
    """Return the discovered metadata for one corpus."""
    if corpus_name == LEGACY_CORPUS_ID:
        if not include_legacy:
            raise ValueError("Invalid corpus name.")
        legacy_paths = resolve_corpus_paths(LEGACY_CORPUS_ID, legacy_dir=legacy_dir)
        if not legacy_paths.root.is_dir():
            raise FileNotFoundError(f"Legacy corpus directory not found: {legacy_paths.root}")
        return _summarize_corpus_directory(
            LEGACY_CORPUS_ID,
            legacy_paths,
            display_name=LEGACY_CORPUS_LABEL,
            is_legacy=True,
        )

    name = _validate_corpus_name(corpus_name)
    for corpus in discover_corpora(corpora_dir, include_legacy=include_legacy, legacy_dir=legacy_dir):
        if corpus["name"] == name:
            return corpus

    raise FileNotFoundError(f"Corpus '{name}' does not exist.")


def get_corpus_artifact_stamp(
    corpus_id: str,
    corpora_dir: Path | None = None,
    *,
    legacy_dir: Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Return deterministic (filename, mtime_ns, size) tokens for cache invalidation."""
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    watched = (
        paths.chunks,
        paths.vector_index,
        paths.knowledge_graph,
        paths.manifest,
        resolve_extractions_path(paths),
        paths.entity_corrections,
        paths.page_quality_report,
    )
    stamp = []
    for path in watched:
        if path.is_file():
            stat = path.stat()
            stamp.append((path.name, stat.st_mtime_ns, stat.st_size))
        else:
            stamp.append((path.name, 0, 0))
    return tuple(stamp)


def list_source_pdfs(
    corpus_id: str,
    corpora_dir: Path | None = None,
    *,
    legacy_dir: Path | None = None,
) -> list[Path]:
    """Return discovered source PDF files stored for a corpus."""
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    if corpus_id == LEGACY_CORPUS_ID:
        candidate = paths.documents / "SR-71.pdf"
        return [candidate] if candidate.is_file() else []

    candidates: list[Path] = []
    for folder in (paths.documents, paths.root / "documents"):
        if folder.is_dir():
            candidates.extend(
                path for path in folder.rglob("*")
                if path.is_file() and path.suffix.casefold() == ".pdf"
            )
    return sorted(set(candidates), key=lambda item: item.as_posix().casefold())


def save_uploaded_pdfs(
    corpus_name: str,
    files: Iterable[tuple[str, bytes]],
    corpora_dir: Path | None = None,
) -> list[Path]:
    """Safely save uploaded PDF payloads inside a corpus's source_documents directory."""
    if corpus_name == LEGACY_CORPUS_ID:
        raise ValueError("Cannot upload PDFs into the read-only Legacy SR-71 workspace.")

    paths = create_corpus(corpus_name, corpora_dir)
    target_dir = paths.documents.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for raw_name, content in files:
        filename = Path(raw_name).name.strip()
        if not filename or filename in {".", ".."} or filename.casefold().endswith(".pdf") is False:
            raise ValueError(f"Invalid PDF filename: {raw_name!r}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]*\.pdf", filename, re.IGNORECASE):
            raise ValueError(f"Unsupported characters in PDF filename: {filename!r}")

        destination = (target_dir / filename).resolve()
        if not destination.is_relative_to(target_dir):
            raise ValueError("Upload path escapes corpus source_documents directory.")

        temporary = destination.with_suffix(".pdf.tmp")
        temporary.write_bytes(content)
        os.replace(temporary, destination)
        saved.append(destination)

    return saved


def clear_answer_cache(
    corpus_id: str,
    corpora_dir: Path | None = None,
    *,
    legacy_dir: Path | None = None,
) -> bool:
    """Delete a corpus's answer_cache.json if present; return True if removed."""
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    if paths.answer_cache.is_file():
        paths.answer_cache.unlink()
        return True
    return False
