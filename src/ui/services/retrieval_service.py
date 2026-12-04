"""Cached retriever lifecycle, artifact-based invalidation, and query execution."""

from __future__ import annotations

from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

from src.retrieval.answer import answer_question
from src.retrieval.hybrid import HybridRetriever
from src.ui.services.corpus_manager import (
    get_corpus_artifact_stamp,
    resolve_corpus_paths,
)
from src.ui.services.settings_service import (
    AppSettings,
    build_gemini_client,
    get_api_key_fingerprint,
    get_runtime_api_key,
)


def check_corpus_retrieval_readiness(
    corpus_id: str,
    corpora_dir: Path | None = None,
    *,
    legacy_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify required retrieval artifacts exist for the selected corpus."""
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    missing = [
        label
        for label, path in (
            ("chunks.json", paths.chunks),
            ("vector_index.json", paths.vector_index),
            ("knowledge_graph.json", paths.knowledge_graph),
        )
        if not path.is_file()
    ]
    return {
        "ready": not missing,
        "missing": missing,
        "paths": paths,
    }


def _build_retriever_instance(
    chunks_path: str,
    index_path: str,
    graph_path: str,
    model: str,
    dimensions: int,
    api_key: str | None = None,
) -> HybridRetriever:
    client = build_gemini_client(api_key)
    return HybridRetriever(
        chunks_path=Path(chunks_path),
        index_path=Path(index_path),
        graph_path=Path(graph_path),
        model=model,
        dimensions=dimensions,
        client=client,
    )


try:
    import streamlit as st

    @st.cache_resource(max_entries=4, show_spinner=False)
    def _cached_retriever(
        corpus_id: str,
        chunks_path: str,
        index_path: str,
        graph_path: str,
        model: str,
        dimensions: int,
        artifact_stamp: tuple,
        api_key_fingerprint: str,
        _api_key: str | None = None,
    ) -> HybridRetriever:
        return _build_retriever_instance(
            chunks_path=chunks_path,
            index_path=index_path,
            graph_path=graph_path,
            model=model,
            dimensions=dimensions,
            api_key=_api_key,
        )
except Exception:
    _cached_retriever = None


def get_retriever(
    corpus_id: str,
    *,
    settings: AppSettings,
    state: MutableMapping[str, Any] | None = None,
    corpora_dir: Path | None = None,
    legacy_dir: Path | None = None,
    use_streamlit_cache: bool = True,
) -> HybridRetriever:
    """Load a HybridRetriever invalidated automatically when corpus artifacts change."""
    readiness = check_corpus_retrieval_readiness(
        corpus_id,
        corpora_dir,
        legacy_dir=legacy_dir,
    )
    if not readiness["ready"]:
        raise FileNotFoundError(
            f"Corpus '{corpus_id}' is missing required artifacts: "
            f"{', '.join(readiness['missing'])}"
        )

    paths = readiness["paths"]
    stamp = get_corpus_artifact_stamp(
        corpus_id,
        corpora_dir,
        legacy_dir=legacy_dir,
    )
    runtime_key = get_runtime_api_key(state)
    key_fp = get_api_key_fingerprint(state)

    if use_streamlit_cache and _cached_retriever is not None:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx

            if get_script_run_ctx() is not None:
                return _cached_retriever(
                    corpus_id,
                    str(paths.chunks),
                    str(paths.vector_index),
                    str(paths.knowledge_graph),
                    settings.embedding_model,
                    settings.embedding_dimensions,
                    stamp,
                    key_fp,
                    _api_key=runtime_key,
                )
        except Exception:
            pass

    return _build_retriever_instance(
        chunks_path=str(paths.chunks),
        index_path=str(paths.vector_index),
        graph_path=str(paths.knowledge_graph),
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        api_key=runtime_key,
    )


def execute_chat_query(
    corpus_id: str,
    question: str,
    *,
    settings: AppSettings,
    top_k: int | None = None,
    use_cache: bool | None = None,
    conversation_history: list[dict[str, Any]] | None = None,
    enable_routing: bool = True,
    stream_callback=None,
    state: MutableMapping[str, Any] | None = None,
    retriever: HybridRetriever | None = None,
    corpora_dir: Path | None = None,
    legacy_dir: Path | None = None,
) -> dict[str, Any]:
    """Run intent routing, optional hybrid retrieval, and answer generation for one corpus."""
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    active_retriever = retriever or get_retriever(
        corpus_id,
        settings=settings,
        state=state,
        corpora_dir=corpora_dir,
        legacy_dir=legacy_dir,
    )
    effective_top_k = top_k or settings.default_top_k
    effective_cache = settings.use_answer_cache if use_cache is None else use_cache

    answer_result = answer_question(
        question,
        model=settings.generation_model,
        context_top_k=effective_top_k,
        client=active_retriever.client,
        retriever=active_retriever,
        stream_callback=stream_callback,
        use_cache=effective_cache,
        cache_path=paths.answer_cache,
        conversation_history=conversation_history,
        enable_routing=enable_routing,
    )

    return {
        "corpus_id": corpus_id,
        "question": answer_result["question"],
        "answer": answer_result["answer"],
        "citations": answer_result["citations"],
        "model": answer_result.get("model", settings.generation_model),
        "intent": answer_result.get("intent", "workspace_rag"),
        "routing": answer_result.get("routing", {}),
        "timings": answer_result["timings"],
        "retrieval": answer_result.get("retrieval", {"chunks": [], "relationships": [], "routing": {}}),
    }
