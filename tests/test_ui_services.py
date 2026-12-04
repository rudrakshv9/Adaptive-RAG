import json
import threading
import time
from types import SimpleNamespace

import pytest

from src.ui.config import LEGACY_CORPUS_ID
from src.ui.services.corpus_manager import (
    clear_answer_cache,
    create_corpus,
    discover_corpora,
    get_corpus_artifact_stamp,
    list_source_pdfs,
    resolve_corpus_paths,
    resolve_extractions_path,
    save_uploaded_pdfs,
)
from src.ui.services.evaluation_manager import summarize_evaluation_result
from src.ui.services.job_manager import (
    JobManager,
    submit_graph_build_job,
    submit_vector_index_job,
)
from src.ui.services.retrieval_service import (
    check_corpus_retrieval_readiness,
    execute_chat_query,
    get_retriever,
)
from src.ui.services.session_service import (
    append_chat_message,
    clear_chat_history,
    get_active_corpus_id,
    get_chat_history,
    get_session_id,
    set_active_corpus_id,
)
from src.ui.services.settings_service import (
    AppSettings,
    get_api_key_fingerprint,
    get_environment_status,
    get_runtime_api_key,
    get_settings,
    load_default_settings,
    set_runtime_api_key,
    update_settings,
)


def test_unified_corpus_resolution_supports_legacy_and_alternate_extractions(tmp_path):
    corpora_dir = tmp_path / "corpora"
    legacy_dir = tmp_path / "processed"
    legacy_dir.mkdir()
    (legacy_dir / "chunks.json").write_text(
        json.dumps([{"chunk_id": "c1", "source": "SR-71.pdf", "page": 1, "text": "x"}]),
        encoding="utf-8",
    )
    (legacy_dir / "extractions.json").write_text('{"format_version": 1, "results": {}}', encoding="utf-8")

    corpus_paths = create_corpus("alpha", corpora_dir)
    (corpus_paths.root / "extractions.json").write_text(
        '{"format_version": 1, "results": {}}', encoding="utf-8"
    )

    discovered = discover_corpora(corpora_dir, include_legacy=True, legacy_dir=legacy_dir)
    by_name = {item["name"]: item for item in discovered}

    assert set(by_name) == {"alpha", LEGACY_CORPUS_ID}
    assert by_name["alpha"]["has_extractions"] is True
    assert resolve_extractions_path(corpus_paths) == corpus_paths.root / "extractions.json"
    assert by_name[LEGACY_CORPUS_ID]["is_legacy"] is True
    assert by_name[LEGACY_CORPUS_ID]["document_count"] == 1
    assert by_name[LEGACY_CORPUS_ID]["chunk_count"] == 1

    resolved_legacy = resolve_corpus_paths(LEGACY_CORPUS_ID, corpora_dir, legacy_dir=legacy_dir)
    assert resolved_legacy.root == legacy_dir.resolve()


def test_save_uploaded_pdfs_sanitizes_and_rejects_traversal_and_legacy(tmp_path):
    corpora_dir = tmp_path / "corpora"

    with pytest.raises(ValueError, match="Legacy"):
        save_uploaded_pdfs(LEGACY_CORPUS_ID, [("a.pdf", b"%PDF-1.4")], corpora_dir)

    with pytest.raises(ValueError, match="Invalid PDF"):
        save_uploaded_pdfs("demo", [("notes.txt", b"hello")], corpora_dir)

    saved = save_uploaded_pdfs(
        "demo",
        [("../../nested/manual.pdf", b"%PDF-1.4")],
        corpora_dir,
    )
    assert len(saved) == 1
    assert saved[0].name == "manual.pdf"
    assert saved[0].parent == (corpora_dir / "demo" / "source_documents").resolve()
    assert list_source_pdfs("demo", corpora_dir) == saved


def test_artifact_stamp_changes_when_artifact_updates(tmp_path):
    corpora_dir = tmp_path / "corpora"
    paths = create_corpus("stamped", corpora_dir)

    stamp_before = get_corpus_artifact_stamp("stamped", corpora_dir)
    paths.chunks.write_text('[{"chunk_id": "c1"}]', encoding="utf-8")
    stamp_after = get_corpus_artifact_stamp("stamped", corpora_dir)

    assert stamp_before != stamp_after

    paths.answer_cache.write_text("{}", encoding="utf-8")
    assert clear_answer_cache("stamped", corpora_dir) is True
    assert clear_answer_cache("stamped", corpora_dir) is False


def test_session_service_isolates_sessions_and_chat_histories():
    state_a = {}
    state_b = {}

    sid_a = get_session_id(state_a)
    sid_b = get_session_id(state_b)
    assert sid_a != sid_b
    assert get_session_id(state_a) == sid_a

    assert get_active_corpus_id(["c1", "c2"], state_a) == "c1"
    set_active_corpus_id("c2", state_a)
    assert get_active_corpus_id(["c1", "c2"], state_a) == "c2"
    assert get_active_corpus_id(["c1"], state_a) == "c1"

    append_chat_message("c1", {"role": "user", "content": "Hello c1"}, state_a)
    append_chat_message("c2", {"role": "user", "content": "Hello c2"}, state_a)
    assert len(get_chat_history("c1", state_a)) == 1
    assert len(get_chat_history("c2", state_a)) == 1
    assert get_chat_history("c1", state_b) == []

    clear_chat_history("c1", state_a)
    assert get_chat_history("c1", state_a) == []
    assert len(get_chat_history("c2", state_a)) == 1


def test_settings_service_validates_persists_and_masks_runtime_key(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    state = {}
    settings_file = tmp_path / "ui_settings.json"
    settings = get_settings(state, settings_path=settings_file)
    assert settings.default_top_k == 8

    updated = AppSettings(default_top_k=5, default_chunk_size=300, default_overlap=50)
    update_settings(updated, state, persist=True, settings_path=settings_file)
    assert settings_file.is_file()
    reloaded = load_default_settings(settings_path=settings_file)
    assert reloaded.default_top_k == 5
    assert reloaded.default_chunk_size == 300

    with pytest.raises(ValueError, match="Overlap"):
        AppSettings(default_chunk_size=100, default_overlap=100).validate()

    set_runtime_api_key("secret-session-key", state)
    assert get_runtime_api_key(state) == "secret-session-key"
    fp = get_api_key_fingerprint(state)
    assert fp.startswith("session:")
    assert "secret-session-key" not in fp
    assert "secret-session-key" not in settings_file.read_text(encoding="utf-8")

    env_status = get_environment_status(state)
    assert env_status["api_key_configured"] is True
    assert env_status["api_key_source"] == "session"


def test_job_manager_ownership_corpus_lock_and_cancellation(tmp_path):
    manager = JobManager(max_workers=1)
    try:
        gate = threading.Event()
        entered = threading.Event()

        def blocking_runner(progress_cb, cancel_event):
            entered.set()
            progress_cb(1, 2, "Step 1")
            gate.wait(timeout=2.0)
            if cancel_event.is_set():
                raise InterruptedError("Stopped by test")
            progress_cb(2, 2, "Step 2")
            return {"ok": True}

        job_id = manager.submit_job(
            job_type="vector_index",
            corpus_id="corpus_1",
            title="Index corpus_1",
            owner_session_id="session_a",
            runner=blocking_runner,
        )
        assert entered.wait(timeout=2.0)

        # Duplicate active job on same corpus is rejected even from another session.
        with pytest.raises(ValueError, match="already"):
            manager.submit_job(
                job_type="graph_build",
                corpus_id="corpus_1",
                title="Conflict",
                owner_session_id="session_b",
                runner=lambda cb, ev: None,
            )

        # Session B cannot view or cancel Session A's job.
        assert manager.get_job(job_id, owner_session_id="session_b") is None
        assert manager.list_jobs(owner_session_id="session_b") == []
        assert manager.cancel_job(job_id, owner_session_id="session_b") is False

        # Session A can inspect and cancel.
        snap = manager.get_job(job_id, owner_session_id="session_a")
        assert snap is not None and snap["status"] == "running"
        assert manager.cancel_job(job_id, owner_session_id="session_a") is True
        gate.set()

        deadline = time.time() + 2.0
        while time.time() < deadline:
            snap = manager.get_job(job_id, owner_session_id="session_a")
            if snap["status"] == "cancelled":
                break
            time.sleep(0.02)
        assert snap["status"] == "cancelled"
    finally:
        manager.shutdown(wait=True)


def test_job_manager_graph_build_and_vector_index_helpers(tmp_path, monkeypatch):
    corpora_dir = tmp_path / "corpora"
    paths = create_corpus("demo", corpora_dir)
    paths.chunks.write_text(
        json.dumps([
            {"chunk_id": "c1", "source": "doc.pdf", "page": 1, "text": "Pump drives fluid."}
        ]),
        encoding="utf-8",
    )
    paths.graph_extractions.write_text(
        json.dumps({
            "format_version": 1,
            "results": {
                "c1": {
                    "fingerprint": "fp",
                    "result": {
                        "status": "success",
                        "chunk_id": "c1",
                        "source": "doc.pdf",
                        "page": 1,
                        "entities": [
                            {"name": "Pump", "type": "TECHNOLOGY"},
                            {"name": "Fluid", "type": "OTHER"},
                        ],
                        "relationships": [
                            {
                                "source": "Pump",
                                "relation": "DRIVES",
                                "target": "Fluid",
                                "evidence": "Pump drives fluid.",
                            }
                        ],
                    },
                }
            },
        }),
        encoding="utf-8",
    )

    manager = JobManager(max_workers=1)
    try:
        build_id = submit_graph_build_job(
            manager,
            owner_session_id="sess1",
            corpus_id="demo",
            corpora_dir=corpora_dir,
        )
        deadline = time.time() + 3.0
        while time.time() < deadline:
            snap = manager.get_job(build_id, owner_session_id="sess1")
            if snap["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        assert snap["status"] == "completed"
        assert snap["result"]["node_count"] == 2
        assert paths.knowledge_graph.is_file()
        assert paths.knowledge_graph_graphml.is_file()

        monkeypatch.setattr(
            "src.ui.services.job_manager.build_gemini_client",
            lambda api_key=None: SimpleNamespace(
                models=SimpleNamespace(
                    embed_content=lambda **kwargs: SimpleNamespace(
                        embeddings=[SimpleNamespace(values=[1.0, 0.0])]
                    )
                )
            ),
        )
        settings = AppSettings(
            embedding_model="fake-embed",
            embedding_dimensions=2,
            default_batch_size=1,
            default_request_interval=0.0,
        )
        idx_id = submit_vector_index_job(
            manager,
            owner_session_id="sess1",
            corpus_id="demo",
            settings=settings,
            corpora_dir=corpora_dir,
        )
        deadline = time.time() + 3.0
        while time.time() < deadline:
            idx_snap = manager.get_job(idx_id, owner_session_id="sess1")
            if idx_snap["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        assert idx_snap["status"] == "completed"
        assert idx_snap["result"]["embedded"] == 1
        assert paths.vector_index.is_file()
    finally:
        manager.shutdown(wait=True)


def test_retrieval_service_readiness_and_isolated_query(tmp_path, monkeypatch):
    corpora_dir = tmp_path / "corpora"
    paths = create_corpus("ready_corpus", corpora_dir)

    readiness = check_corpus_retrieval_readiness("ready_corpus", corpora_dir)
    assert readiness["ready"] is False
    assert set(readiness["missing"]) == {
        "chunks.json",
        "vector_index.json",
        "knowledge_graph.json",
    }

    paths.chunks.write_text(
        json.dumps([
            {"chunk_id": "c1", "source": "doc.pdf", "page": 1, "text": "The pump moves fluid."}
        ]),
        encoding="utf-8",
    )
    from src.retrieval.index import _fingerprint

    fp = _fingerprint(
        {"chunk_id": "c1", "source": "doc.pdf", "page": 1, "text": "The pump moves fluid."},
        "fake-embed",
        2,
    )
    paths.vector_index.write_text(
        json.dumps({
            "format_version": 1,
            "model": "fake-embed",
            "dimensions": 2,
            "entries": {
                "c1": {"source": "doc.pdf", "page": 1, "fingerprint": fp, "embedding": [1.0, 0.0]}
            },
        }),
        encoding="utf-8",
    )
    paths.knowledge_graph.write_text(
        json.dumps({"metadata": {}, "nodes": [], "edges": []}),
        encoding="utf-8",
    )

    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 0.0])]
            ),
            generate_content=lambda **kwargs: SimpleNamespace(
                text=json.dumps({"answer": "The pump moves fluid [C1].", "citations": ["C1"]})
            ),
        )
    )
    monkeypatch.setattr(
        "src.ui.services.retrieval_service.build_gemini_client",
        lambda api_key=None: fake_client,
    )
    monkeypatch.setattr(
        "src.retrieval.answer._wait_for_generation_slot",
        lambda: 0.0,
    )

    settings = AppSettings(
        generation_model="fake-gen",
        embedding_model="fake-embed",
        embedding_dimensions=2,
        default_top_k=3,
    )
    retriever = get_retriever(
        "ready_corpus",
        settings=settings,
        corpora_dir=corpora_dir,
        use_streamlit_cache=False,
    )
    result = execute_chat_query(
        "ready_corpus",
        "What does the pump do?",
        settings=settings,
        retriever=retriever,
        corpora_dir=corpora_dir,
    )

    assert "The pump moves fluid" in result["answer"]
    assert paths.answer_cache.is_file()


def test_summarize_evaluation_result_handles_rag_and_retrieval_reports(tmp_path):
    rag_path = tmp_path / "rag.json"
    rag_path.write_text(
        json.dumps({
            "set_id": "s1",
            "mode": "full",
            "top_k": 8,
            "summary": {"citation_hit_rate": 1.0},
            "results": [],
        }),
        encoding="utf-8",
    )
    ret_path = tmp_path / "ret.json"
    ret_path.write_text(
        json.dumps({
            "corpus": "multi",
            "question_count": 25,
            "baseline": {"metrics": {"recall@3": 0.87}},
            "adaptive_graphrag": {"metrics": {"recall@3": 0.91}, "routes": {"vector_first": 21}},
            "difference": {"recall@3": 0.04},
        }),
        encoding="utf-8",
    )

    rag_summary = summarize_evaluation_result(rag_path)
    ret_summary = summarize_evaluation_result(ret_path)

    assert rag_summary["kind"] == "rag_evaluation"
    assert rag_summary["summary"]["citation_hit_rate"] == 1.0
    assert ret_summary["kind"] == "retrieval_benchmark"
    assert ret_summary["adaptive_metrics"]["recall@3"] == 0.91
