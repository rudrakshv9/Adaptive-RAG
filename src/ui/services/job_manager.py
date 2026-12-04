"""Thread-safe background job runner with session ownership and corpus locking."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.graph.builder import (
    build_knowledge_graph,
    export_graph,
    load_chunk_ids,
    load_entity_corrections,
    load_extractions,
)
from src.graph.extractor import run_bulk_extraction
from src.ingestion.corpus import ingest_corpus
from src.retrieval.evaluate import run_evaluation
from src.retrieval.evaluate_retrieval import run_retrieval_evaluation
from src.retrieval.index import build_vector_index
from src.ui.config import LEGACY_CORPUS_ID
from src.ui.services.connectivity_service import classify_and_format_error
from src.ui.services.corpus_manager import (
    resolve_corpus_paths,
    resolve_extractions_path,
)
from src.ui.services.settings_service import AppSettings, build_gemini_client


_MAX_LOG_LINES = 200
_ACTIVE_STATUSES = {"queued", "running"}


@dataclass
class _JobEntry:
    job_id: str
    owner_session_id: str
    corpus_id: str
    job_type: str
    title: str
    status: str = "queued"
    progress: float = 0.0
    current: int = 0
    total: int = 0
    message: str = "Queued"
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def snapshot(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "owner_session_id": self.owner_session_id,
            "corpus_id": self.corpus_id,
            "job_type": self.job_type,
            "title": self.title,
            "status": self.status,
            "progress": self.progress,
            "current": self.current,
            "total": self.total,
            "message": self.message,
            "logs": list(self.logs),
            "result": dict(self.result) if isinstance(self.result, dict) else self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "cancel_requested": self.cancel_event.is_set(),
        }


class JobManager:
    """Process-local sequential executor for long-running RAG pipeline operations.

    Worker threads never import or interact with Streamlit or session_state.
    """

    def __init__(self, max_workers: int = 1) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _JobEntry] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="adaptive-rag-job",
        )

    def submit_job(
        self,
        *,
        job_type: str,
        corpus_id: str,
        title: str,
        owner_session_id: str,
        runner: Callable[[Callable[[int, int, str], None], threading.Event], Any],
        allow_concurrent_same_corpus: bool = False,
    ) -> str:
        """Schedule a background job; reject conflicting active jobs on the same corpus."""
        if not owner_session_id or not isinstance(owner_session_id, str):
            raise ValueError("owner_session_id must be a non-empty string.")

        job_id = uuid4().hex[:12]
        with self._lock:
            if not allow_concurrent_same_corpus:
                conflict = next(
                    (
                        entry for entry in self._jobs.values()
                        if entry.corpus_id == corpus_id and entry.status in _ACTIVE_STATUSES
                    ),
                    None,
                )
                if conflict is not None:
                    raise ValueError(
                        f"A {conflict.job_type} job ({conflict.job_id}) is already "
                        f"{conflict.status} for corpus '{corpus_id}'."
                    )

            entry = _JobEntry(
                job_id=job_id,
                owner_session_id=owner_session_id,
                corpus_id=corpus_id,
                job_type=job_type,
                title=title,
            )
            self._jobs[job_id] = entry

        self._executor.submit(self._run_entry, job_id, runner)
        return job_id

    def _append_log(self, entry: _JobEntry, line: str) -> None:
        if not line:
            return
        entry.logs.append(line)
        if len(entry.logs) > _MAX_LOG_LINES:
            entry.logs = entry.logs[-_MAX_LOG_LINES:]

    def _run_entry(
        self,
        job_id: str,
        runner: Callable[[Callable[[int, int, str], None], threading.Event], Any],
    ) -> None:
        with self._lock:
            entry = self._jobs[job_id]
            if entry.cancel_event.is_set() or entry.status == "cancelled":
                entry.status = "cancelled"
                entry.finished_at = time.time()
                entry.message = "Cancelled before start"
                return
            entry.status = "running"
            entry.started_at = time.time()
            entry.message = "Running"
            cancel_event = entry.cancel_event

        def progress_cb(current: int, total: int, message: str = "") -> None:
            with self._lock:
                target = self._jobs[job_id]
                target.current = max(0, int(current))
                target.total = max(0, int(total))
                target.progress = (
                    min(1.0, target.current / target.total)
                    if target.total > 0
                    else 0.0
                )
                if message:
                    target.message = message
                    self._append_log(target, message)

        try:
            result = runner(progress_cb, cancel_event)
        except InterruptedError as exc:
            with self._lock:
                target = self._jobs[job_id]
                target.status = "cancelled"
                target.finished_at = time.time()
                target.message = str(exc) or "Cancelled"
                self._append_log(target, target.message)
        except Exception as exc:
            with self._lock:
                target = self._jobs[job_id]
                if target.cancel_event.is_set():
                    target.status = "cancelled"
                    target.message = "Cancelled"
                else:
                    friendly_msg, is_conn = classify_and_format_error(exc)
                    target.status = "failed"
                    target.error = friendly_msg
                    target.message = friendly_msg if is_conn else f"Failed: {friendly_msg}"
                target.finished_at = time.time()
                self._append_log(target, target.message)
        else:
            with self._lock:
                target = self._jobs[job_id]
                if target.cancel_event.is_set():
                    target.status = "cancelled"
                    target.message = "Cancelled"
                else:
                    target.status = "completed"
                    target.progress = 1.0
                    target.result = result
                    target.message = "Completed"
                target.finished_at = time.time()
                self._append_log(target, target.message)

    def get_job(
        self,
        job_id: str,
        *,
        owner_session_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                return None
            if owner_session_id is not None and entry.owner_session_id != owner_session_id:
                return None
            return entry.snapshot()

    def list_jobs(
        self,
        *,
        owner_session_id: str | None = None,
        corpus_id: str | None = None,
        include_all_sessions: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock:
            entries = list(self._jobs.values())
            if owner_session_id is not None and not include_all_sessions:
                entries = [
                    item for item in entries
                    if item.owner_session_id == owner_session_id
                ]
            if corpus_id is not None:
                entries = [
                    item for item in entries
                    if item.corpus_id == corpus_id
                ]
            entries.sort(key=lambda item: item.created_at, reverse=True)
            return [item.snapshot() for item in entries]

    def has_active_job(self, corpus_id: str | None = None) -> bool:
        with self._lock:
            return any(
                entry.status in _ACTIVE_STATUSES
                and (corpus_id is None or entry.corpus_id == corpus_id)
                for entry in self._jobs.values()
            )

    def cancel_job(
        self,
        job_id: str,
        *,
        owner_session_id: str | None = None,
    ) -> bool:
        with self._lock:
            entry = self._jobs.get(job_id)
            if entry is None:
                return False
            if owner_session_id is not None and entry.owner_session_id != owner_session_id:
                return False
            if entry.status not in _ACTIVE_STATUSES:
                return False
            entry.cancel_event.set()
            if entry.status == "queued":
                entry.status = "cancelled"
                entry.finished_at = time.time()
                entry.message = "Cancelled"
            else:
                entry.message = "Cancellation requested..."
            return True

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)


_FALLBACK_LOCK = threading.Lock()
_FALLBACK_MANAGER: JobManager | None = None


def _get_streamlit_job_manager() -> JobManager | None:
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is None:
            return None

        @st.cache_resource(show_spinner=False)
        def _cached_manager() -> JobManager:
            return JobManager()

        return _cached_manager()
    except Exception:
        return None


def get_job_manager() -> JobManager:
    """Return the shared process-wide JobManager singleton."""
    st_manager = _get_streamlit_job_manager()
    if st_manager is not None:
        return st_manager
    global _FALLBACK_MANAGER
    with _FALLBACK_LOCK:
        if _FALLBACK_MANAGER is None:
            _FALLBACK_MANAGER = JobManager()
        return _FALLBACK_MANAGER


# ---------------------------------------------------------------------
# Pipeline job submission helpers
# ---------------------------------------------------------------------

def submit_ingestion_job(
    manager: JobManager,
    *,
    owner_session_id: str,
    corpus_id: str,
    input_path: Path,
    chunk_size: int = 500,
    overlap: int = 100,
    ocr_fallback: bool = False,
    quality_report_only: bool = False,
    ocr_dpi: int = 300,
    corpora_dir: Path | None = None,
) -> str:
    if corpus_id == LEGACY_CORPUS_ID:
        raise ValueError("Cannot ingest into the Legacy SR-71 workspace.")
    paths = resolve_corpus_paths(corpus_id, corpora_dir)
    label = "Quality report" if quality_report_only else "Document ingestion"

    def _runner(progress_cb, cancel_event):
        def _on_pdf(index: int, total: int, source: str) -> None:
            if cancel_event.is_set():
                raise InterruptedError("Ingestion cancelled.")
            progress_cb(index, total, f"Processed {source} ({index}/{total})")

        return ingest_corpus(
            input_path,
            paths.root,
            chunk_size=chunk_size,
            overlap=overlap,
            ocr_fallback=ocr_fallback,
            quality_report_only=quality_report_only,
            ocr_dpi=ocr_dpi,
            progress_callback=_on_pdf,
        )

    return manager.submit_job(
        job_type="quality_report" if quality_report_only else "ingestion",
        corpus_id=corpus_id,
        title=f"{label}: {corpus_id}",
        owner_session_id=owner_session_id,
        runner=_runner,
    )


def submit_vector_index_job(
    manager: JobManager,
    *,
    owner_session_id: str,
    corpus_id: str,
    settings: AppSettings,
    api_key: str | None = None,
    batch_size: int | None = None,
    request_interval: float | None = None,
    corpora_dir: Path | None = None,
    legacy_dir: Path | None = None,
) -> str:
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    effective_batch_size = batch_size or settings.default_batch_size
    effective_interval = (
        settings.default_request_interval
        if request_interval is None
        else request_interval
    )

    def _runner(progress_cb, cancel_event):
        client = build_gemini_client(api_key)

        def _on_batch(embedded: int, total: int) -> None:
            progress_cb(embedded, total, f"Embedded {embedded}/{total} pending chunks")

        return build_vector_index(
            chunks_path=paths.chunks,
            index_path=paths.vector_index,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            batch_size=effective_batch_size,
            request_interval_seconds=effective_interval,
            client=client,
            progress_callback=_on_batch,
            cancel_event=cancel_event,
        )

    return manager.submit_job(
        job_type="vector_index",
        corpus_id=corpus_id,
        title=f"Vector index: {corpus_id}",
        owner_session_id=owner_session_id,
        runner=_runner,
    )


def submit_graph_extraction_job(
    manager: JobManager,
    *,
    owner_session_id: str,
    corpus_id: str,
    settings: AppSettings,
    api_key: str | None = None,
    group_size: int | None = None,
    max_attempts: int | None = None,
    corpora_dir: Path | None = None,
    legacy_dir: Path | None = None,
) -> str:
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    extractions_path = resolve_extractions_path(paths)
    effective_group = group_size or settings.default_group_size
    effective_attempts = max_attempts or settings.default_max_attempts

    def _runner(progress_cb, cancel_event):
        client = build_gemini_client(api_key)

        def _on_chunk(done: int, total: int, chunk_id: str, status: str) -> None:
            progress_cb(done, total, f"{chunk_id}: {status} ({done}/{total})")

        return run_bulk_extraction(
            max_workers=1,
            max_attempts=effective_attempts,
            model=settings.generation_model,
            chunks_path=paths.chunks,
            output_path=extractions_path,
            group_size=effective_group,
            client=client,
            progress_callback=_on_chunk,
            cancel_event=cancel_event,
        )

    return manager.submit_job(
        job_type="graph_extraction",
        corpus_id=corpus_id,
        title=f"Graph extraction: {corpus_id}",
        owner_session_id=owner_session_id,
        runner=_runner,
    )


def submit_graph_build_job(
    manager: JobManager,
    *,
    owner_session_id: str,
    corpus_id: str,
    corpora_dir: Path | None = None,
    legacy_dir: Path | None = None,
) -> str:
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)
    extractions_path = resolve_extractions_path(paths)

    def _runner(progress_cb, cancel_event):
        if cancel_event.is_set():
            raise InterruptedError("Graph build cancelled.")
        progress_cb(1, 3, "Loading extraction results and entity corrections")
        extraction_results = load_extractions(extractions_path)
        corrections = load_entity_corrections(paths.entity_corrections)
        valid_ids = load_chunk_ids(paths.chunks) if paths.chunks.is_file() else None

        if cancel_event.is_set():
            raise InterruptedError("Graph build cancelled.")
        progress_cb(2, 3, "Constructing MultiDiGraph")
        graph, diagnostics, ok_count, fail_count = build_knowledge_graph(
            extraction_results,
            corrections,
            valid_chunk_ids=valid_ids,
        )

        progress_cb(3, 3, "Exporting JSON and GraphML")
        export_graph(
            graph,
            diagnostics,
            ok_count,
            fail_count,
            json_output_path=paths.knowledge_graph,
            graphml_output_path=paths.knowledge_graph_graphml,
        )
        return {
            "successful_chunks": ok_count,
            "failed_or_skipped_chunks": fail_count,
            "node_count": graph.number_of_nodes(),
            "edge_count": graph.number_of_edges(),
            "stale_chunks_skipped": len(diagnostics.get("stale_chunks", [])),
        }

    return manager.submit_job(
        job_type="graph_build",
        corpus_id=corpus_id,
        title=f"Graph build: {corpus_id}",
        owner_session_id=owner_session_id,
        runner=_runner,
    )


def submit_evaluation_job(
    manager: JobManager,
    *,
    owner_session_id: str,
    corpus_id: str,
    set_path: Path,
    api_key: str | None = None,
    top_k: int = 8,
    retrieval_only: bool = False,
    limit: int | None = None,
    resume_from: Path | None = None,
    output_path: Path | None = None,
    corpora_dir: Path | None = None,
    legacy_dir: Path | None = None,
) -> str:
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)

    def _runner(progress_cb, cancel_event):
        if cancel_event.is_set():
            raise InterruptedError("Evaluation cancelled.")
        client = build_gemini_client(api_key)

        def _on_case(number: int, total: int, message: str) -> None:
            if cancel_event.is_set():
                raise InterruptedError("Evaluation cancelled.")
            progress_cb(number, total, message)

        return run_evaluation(
            set_path=set_path,
            chunks_path=paths.chunks,
            index_path=paths.vector_index,
            graph_path=paths.knowledge_graph,
            limit=limit,
            top_k=top_k,
            retrieval_only=retrieval_only,
            output_path=output_path,
            resume_from=resume_from,
            client=client,
            progress_callback=_on_case,
        )

    return manager.submit_job(
        job_type="evaluation",
        corpus_id=corpus_id,
        title=f"RAG evaluation: {Path(set_path).stem}",
        owner_session_id=owner_session_id,
        runner=_runner,
    )


def submit_retrieval_evaluation_job(
    manager: JobManager,
    *,
    owner_session_id: str,
    corpus_id: str,
    benchmark_path: Path,
    api_key: str | None = None,
    top_k: int = 5,
    output_path: Path | None = None,
    corpora_dir: Path | None = None,
    legacy_dir: Path | None = None,
) -> str:
    paths = resolve_corpus_paths(corpus_id, corpora_dir, legacy_dir=legacy_dir)

    def _runner(progress_cb, cancel_event):
        if cancel_event.is_set():
            raise InterruptedError("Retrieval evaluation cancelled.")
        client = build_gemini_client(api_key)

        def _on_question(
            pos: int,
            total: int,
            qid: str,
            route: str,
            vector_hit: bool,
            adaptive_hit: bool,
            added: int,
        ) -> None:
            if cancel_event.is_set():
                raise InterruptedError("Retrieval evaluation cancelled.")
            progress_cb(
                pos,
                total,
                f"{qid} | route={route} | vector_hit={vector_hit} | adaptive_hit={adaptive_hit} | +{added}",
            )

        return run_retrieval_evaluation(
            benchmark_path=benchmark_path,
            chunks_path=paths.chunks,
            index_path=paths.vector_index,
            graph_path=paths.knowledge_graph,
            top_k=top_k,
            output_path=output_path,
            client=client,
            progress_callback=_on_question,
        )

    return manager.submit_job(
        job_type="retrieval_evaluation",
        corpus_id=corpus_id,
        title=f"Retrieval benchmark: {Path(benchmark_path).stem}",
        owner_session_id=owner_session_id,
        runner=_runner,
    )
