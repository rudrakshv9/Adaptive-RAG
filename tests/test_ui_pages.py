import json
import time
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from src.retrieval.index import _fingerprint
from src.ui.config import LEGACY_CORPUS_ID
from src.ui.views.knowledge_graph import _build_neighborhood_dot
from src.ui.services.corpus_manager import create_corpus
from src.ui.services.settings_service import AppSettings


APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "ui" / "app.py")


@pytest.fixture(autouse=True)
def _default_online_connectivity(monkeypatch):
    from src.ui.services import connectivity_service as cs

    cs.invalidate_connectivity_cache()
    monkeypatch.setattr(
        cs,
        "probe_connectivity",
        lambda: cs._make_status(internet_available=True, gemini_available=True),
    )
    yield
    cs.invalidate_connectivity_cache()


def _write_pdf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def _seed_workspace(tmp_path: Path) -> dict[str, Path]:
    corpora_dir = tmp_path / "corpora"
    legacy_dir = tmp_path / "processed"
    evaluation_dir = tmp_path / "evaluation"
    results_dir = evaluation_dir / "results"
    corpora_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Seed an isolated, retrieval-ready corpus.
    paths = create_corpus("alpha_corpus", corpora_dir)
    _write_pdf(
        paths.documents / "manual.pdf",
        "The hydraulic pump delivers pressurized fluid to the actuator manifold.",
    )
    chunk = {
        "chunk_id": "manual-abc_p1_c0",
        "document_id": "manual-abc",
        "source": "manual.pdf",
        "page": 1,
        "text": "The hydraulic pump delivers pressurized fluid to the actuator manifold.",
    }
    paths.chunks.write_text(json.dumps([chunk]), encoding="utf-8")
    paths.manifest.write_text(
        json.dumps({
            "format_version": 1,
            "corpus_id": "alpha_corpus",
            "document_count": 1,
            "chunk_count": 1,
            "documents": [
                {
                    "document_id": "manual-abc",
                    "source": "manual.pdf",
                    "pdf_page_count": 1,
                    "pages_with_text": 1,
                    "pages_needing_ocr": 0,
                    "ocr_pages_used": 0,
                    "chunk_count": 1,
                    "sha256": "deadbeef12345678",
                }
            ],
        }),
        encoding="utf-8",
    )
    paths.page_quality_report.write_text(
        json.dumps({
            "format_version": 1,
            "report_type": "page_extraction_quality",
            "page_count": 1,
            "summary": {
                "ok_pages": 1,
                "low_text_pages": 0,
                "no_text_pages": 0,
                "suspect_text_pages": 0,
                "pages_needing_ocr": 0,
                "ocr_pages_used": 0,
            },
            "documents": [
                {
                    "source": "manual.pdf",
                    "pages": [
                        {
                            "page": 1,
                            "quality": "ok",
                            "extraction_method": "native",
                            "text_chars": 70,
                            "word_count": 10,
                            "image_count": 0,
                            "ocr_status": "not_needed",
                        }
                    ],
                }
            ],
        }),
        encoding="utf-8",
    )
    fp = _fingerprint(chunk, "gemini-embedding-001", 2)
    paths.vector_index.write_text(
        json.dumps({
            "format_version": 1,
            "model": "gemini-embedding-001",
            "dimensions": 2,
            "entries": {
                "manual-abc_p1_c0": {
                    "source": "manual.pdf",
                    "page": 1,
                    "fingerprint": fp,
                    "embedding": [1.0, 0.0],
                }
            },
        }),
        encoding="utf-8",
    )
    paths.graph_extractions.write_text(
        json.dumps({
            "format_version": 1,
            "results": {
                "manual-abc_p1_c0": {
                    "fingerprint": "ext-fp",
                    "result": {
                        "status": "success",
                        "chunk_id": "manual-abc_p1_c0",
                        "source": "manual.pdf",
                        "page": 1,
                        "entities": [
                            {"name": "Hydraulic pump", "type": "TECHNOLOGY"},
                            {"name": "Actuator manifold", "type": "TECHNOLOGY"},
                        ],
                        "relationships": [
                            {
                                "source": "Hydraulic pump",
                                "relation": "SUPPLIES",
                                "target": "Actuator manifold",
                                "evidence": "The hydraulic pump delivers pressurized fluid to the actuator manifold.",
                            }
                        ],
                    },
                }
            },
        }),
        encoding="utf-8",
    )
    paths.knowledge_graph.write_text(
        json.dumps({
            "metadata": {
                "successful_chunks": 1,
                "failed_or_skipped_chunks": 0,
                "node_count": 2,
                "edge_count": 1,
                "unmatched_relationships_skipped": 0,
            },
            "nodes": [
                {
                    "id": "hydraulic pump",
                    "name": "Hydraulic pump",
                    "aliases": ["Hydraulic pump"],
                    "types": ["TECHNOLOGY"],
                    "descriptions": ["Supplies fluid"],
                    "mentions": [{"source": "manual.pdf", "page": 1, "chunk_id": "manual-abc_p1_c0"}],
                },
                {
                    "id": "actuator manifold",
                    "name": "Actuator manifold",
                    "aliases": ["Actuator manifold"],
                    "types": ["TECHNOLOGY"],
                    "descriptions": ["Receives fluid"],
                    "mentions": [{"source": "manual.pdf", "page": 1, "chunk_id": "manual-abc_p1_c0"}],
                },
            ],
            "edges": [
                {
                    "source": "hydraulic pump",
                    "target": "actuator manifold",
                    "relation": "SUPPLIES",
                    "descriptions": ["Pump supplies manifold"],
                    "evidence": [
                        {
                            "source": "manual.pdf",
                            "page": 1,
                            "chunk_id": "manual-abc_p1_c0",
                            "quote": "The hydraulic pump delivers pressurized fluid to the actuator manifold.",
                        }
                    ],
                }
            ],
            "diagnostics": {
                "malformed_entities": [],
                "malformed_relationships": [],
                "unmatched_relationships": [],
                "collapsed_alias_relationships": [],
            },
        }),
        encoding="utf-8",
    )

    # Seed legacy processed dir cleanly inside tmp_path.
    (legacy_dir / "chunks.json").write_text(json.dumps([chunk]), encoding="utf-8")
    (legacy_dir / "extractions.json").write_text('{"format_version": 1, "results": {}}', encoding="utf-8")

    # Seed evaluation datasets and two result files for comparison.
    (evaluation_dir / "sample_eval.json").write_text(
        json.dumps({
            "set_id": "sample_eval",
            "cases": [
                {
                    "id": "q1",
                    "category": "fact_lookup",
                    "question": "What does the pump do?",
                    "answerable": True,
                    "relevant_chunk_ids": ["manual-abc_p1_c0"],
                }
            ],
        }),
        encoding="utf-8",
    )
    (results_dir / "run_1.json").write_text(
        json.dumps({
            "set_id": "sample_eval",
            "mode": "full",
            "top_k": 8,
            "summary": {
                "case_count": 1,
                "successful_count": 1,
                "retrieval_hit_rate_at_8": 0.9,
                "mean_relevant_chunk_recall_at_8": 0.85,
                "citation_hit_rate": 0.9,
                "abstention_accuracy": 1.0,
            },
            "results": [
                {
                    "case_id": "q1",
                    "category": "fact_lookup",
                    "answerable": True,
                    "routing": {"selected_route": "vector_first"},
                    "retrieval_hit_at_k": True,
                    "relevant_chunk_recall_at_k": 1.0,
                    "citation_hit": True,
                    "abstained": False,
                }
            ],
        }),
        encoding="utf-8",
    )
    (results_dir / "run_2.json").write_text(
        json.dumps({
            "set_id": "sample_eval",
            "mode": "full",
            "top_k": 8,
            "summary": {
                "case_count": 1,
                "successful_count": 1,
                "retrieval_hit_rate_at_8": 1.0,
                "mean_relevant_chunk_recall_at_8": 1.0,
                "citation_hit_rate": 1.0,
                "abstention_accuracy": 1.0,
            },
            "results": [],
        }),
        encoding="utf-8",
    )

    return {
        "corpora_dir": corpora_dir,
        "legacy_dir": legacy_dir,
        "evaluation_dir": evaluation_dir,
        "corpus_paths": paths,
    }


def _new_app(workspace: dict[str, Path], page: str = "Dashboard") -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.session_state["_ui_corpora_dir"] = str(workspace["corpora_dir"])
    at.session_state["_ui_legacy_dir"] = str(workspace["legacy_dir"])
    at.session_state["_ui_evaluation_dir"] = str(workspace["evaluation_dir"])
    at.session_state["active_corpus_id"] = "alpha_corpus"
    at.session_state["active_page"] = page
    at.session_state["ui_app_settings"] = AppSettings(
        generation_model="fake-gen",
        embedding_model="gemini-embedding-001",
        embedding_dimensions=2,
        default_top_k=4,
        default_request_interval=0.0,
    )
    at.run()
    return at


@pytest.mark.parametrize(
    "page_name",
    [
        "Dashboard",
        "Corpora",
        "Settings",
        "Document Ingestion",
        "Vector Index",
        "Graph Extraction",
        "Knowledge Graph",
        "Chat",
        "Evaluation",
    ],
)
def test_all_nine_pages_render_without_exceptions(tmp_path, page_name):
    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page=page_name)

    assert not at.exception
    assert any(page_name in title.value for title in at.title)


def test_corpora_page_creates_corpus(tmp_path):
    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page="Corpora")

    at.text_input[0].set_value("beta_corpus")
    create_btn = next(b for b in at.button if b.label == "Create Corpus")
    create_btn.click()
    at.run()

    assert not at.exception
    assert (workspace["corpora_dir"] / "beta_corpus").is_dir()
    assert at.session_state["active_corpus_id"] == "beta_corpus"


def test_settings_page_updates_defaults_and_session_key(tmp_path):
    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page="Settings")

    at.text_input[0].set_value("temp-session-token")
    apply_btn = next(b for b in at.button if b.label == "Apply Session Key")
    apply_btn.click()
    at.run()

    assert not at.exception
    assert at.session_state["ui_runtime_api_key"] == "temp-session-token"

    clear_btn = next(b for b in at.button if b.label == "Clear Session Key")
    clear_btn.click()
    at.run()
    assert "ui_runtime_api_key" not in at.session_state


def test_graph_extraction_page_adds_entity_correction_and_rebuilds(tmp_path):
    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page="Graph Extraction")

    # Confirm and add an entity correction.
    corr_checkbox = next(
        c for c in at.checkbox if "entity correction" in c.label.lower()
    )
    corr_checkbox.check()
    entity_name_input = next(
        t for t in at.text_input if t.label == "Entity Name"
    )
    entity_name_input.set_value("Pressure Sensor")
    add_btn = next(b for b in at.button if b.label == "Add Entity Correction")
    add_btn.click()
    at.run()

    assert not at.exception
    corr_path = workspace["corpus_paths"].entity_corrections
    assert corr_path.is_file()
    saved_corr = json.loads(corr_path.read_text(encoding="utf-8"))
    assert saved_corr["manual-abc_p1_c0"][0]["name"] == "Pressure Sensor"


def test_knowledge_graph_dot_builder_and_search(tmp_path):
    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page="Knowledge Graph")

    search_box = next(
        t for t in at.text_input if "Search entities" in t.label
    )
    search_box.set_value("hydraulic")
    at.run()
    assert not at.exception

    dot = _build_neighborhood_dot(
        "hydraulic pump",
        {
            "hydraulic pump": {"name": "Hydraulic pump"},
            "actuator manifold": {"name": "Actuator manifold"},
        },
        [
            {
                "source": "hydraulic pump",
                "target": "actuator manifold",
                "relation": "SUPPLIES",
            }
        ],
    )
    assert '"hydraulic pump" -> "actuator manifold"' in dot
    assert 'label="SUPPLIES"' in dot


def test_chat_page_streams_answer_and_isolates_history(tmp_path, monkeypatch):
    workspace = _seed_workspace(tmp_path)

    class _FakeStreamModels:
        def embed_content(self, **kwargs):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content_stream(self, **kwargs):
            text = json.dumps({
                "answer": "The hydraulic pump supplies the actuator manifold [C1].",
                "citations": ["C1"],
            })
            yield SimpleNamespace(text=text[:25])
            yield SimpleNamespace(text=text[25:])

    monkeypatch.setattr(
        "src.ui.services.retrieval_service.build_gemini_client",
        lambda api_key=None: SimpleNamespace(models=_FakeStreamModels()),
    )
    monkeypatch.setattr(
        "src.retrieval.answer._wait_for_generation_slot",
        lambda: 0.0,
    )

    at = _new_app(workspace, page="Chat")
    assert not at.exception

    at.chat_input[0].set_value("What does C1 say the pump supplies?")
    at.run()

    assert not at.exception
    history = at.session_state["chat_histories"]["alpha_corpus"]
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert "What does C1 say the pump supplies?" in history[0]["content"]
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "The hydraulic pump supplies the actuator manifold."
    assert "[manual.pdf, p. 1]" not in history[1]["content"]
    assert "manual-abc_p1_c0" not in history[1]["content"]
    assert "C1:" not in history[1]["content"]
    assert history[1]["citations"][0]["chunk_id"] == "manual-abc_p1_c0"

    rendered_markdown = "\n".join(el.value for el in at.markdown)
    assert "[manual.pdf, p. 1]" not in rendered_markdown
    assert "C1:" not in rendered_markdown
    assert '<span class="ol-cite"' not in rendered_markdown
    assert any("Source 1 · manual.pdf · p. 1 · `manual-abc_p1_c0`" in cap.value for cap in at.caption)
    assert workspace["corpus_paths"].answer_cache.is_file()
    assert LEGACY_CORPUS_ID not in at.session_state["chat_histories"]


def test_chat_removes_all_citations_across_streaming_non_streaming_cached_and_history(tmp_path, monkeypatch):
    workspace = _seed_workspace(tmp_path)

    class _ModeSwitchModels:
        def __init__(self):
            self.mode = "stream"

        def embed_content(self, **kwargs):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content_stream(self, **kwargs):
            if self.mode == "non_stream_fallback":
                raise RuntimeError("unused")
            payload = json.dumps({
                "answer": "Length is 107 ft 5 in [Mach 3.2] underneath [C1].",
                "citations": ["C1"],
            })
            # Split across citation marker to test live streaming presentation cleanup.
            yield SimpleNamespace(text=payload[:payload.index("[C1]") + 2])
            yield SimpleNamespace(text=payload[payload.index("[C1]") + 2:])

        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text=json.dumps({
                    "answer": "Payload bays operate at [50 Hz] with external mounts [C1].",
                    "citations": ["C1"],
                })
            )

    fake_models = _ModeSwitchModels()
    monkeypatch.setattr(
        "src.ui.services.retrieval_service.build_gemini_client",
        lambda api_key=None: SimpleNamespace(models=fake_models),
    )
    monkeypatch.setattr(
        "src.retrieval.answer._wait_for_generation_slot",
        lambda: 0.0,
    )

    at = _new_app(workspace, page="Chat")
    assert not at.exception

    # 1. Live streamed response (and verify raw cache preserves citations while UI strips them).
    prompt_text = "What does the Hydraulic pump supply [SR-71.pdf, p. 6] and [C1]?"
    at.chat_input[0].set_value(prompt_text)
    at.run()
    assert not at.exception

    # 2. Cached response hit using the exact same question (with legacy chunk IDs present on disk).
    cache_payload = json.loads(workspace["corpus_paths"].answer_cache.read_text(encoding="utf-8"))
    for entry in cache_payload["entries"].values():
        entry["answer"] = "Length is 107 ft 5 in [Mach 3.2] underneath [manual.pdf, p. 1, manual-abc_p1_c0; manual.pdf, p. 2]."
    workspace["corpus_paths"].answer_cache.write_text(json.dumps(cache_payload), encoding="utf-8")
    on_disk_before = workspace["corpus_paths"].answer_cache.read_text(encoding="utf-8")

    at.chat_input[0].set_value(prompt_text)
    at.run()
    assert not at.exception
    # On-disk cache file must remain untouched.
    assert workspace["corpus_paths"].answer_cache.read_text(encoding="utf-8") == on_disk_before

    history = at.session_state["chat_histories"]["alpha_corpus"]
    assert len(history) == 4
    # User messages untouched.
    assert history[0]["content"] == prompt_text
    assert history[2]["content"] == prompt_text
    # Both live-streamed and cached assistant answers are clean natural language with technical brackets intact.
    assert history[1]["content"] == "Length is 107 ft 5 in [Mach 3.2] underneath."
    assert history[3]["content"] == "Length is 107 ft 5 in [Mach 3.2] underneath."
    for msg in (history[1], history[3]):
        assert "[manual.pdf, p. 1]" not in msg["content"]
        assert "manual-abc_p1_c0" not in msg["content"]
        assert "[C1]" not in msg["content"]
        assert msg["citations"][0]["chunk_id"] == "manual-abc_p1_c0"

    # Non-streaming path via answer_question retry/non-stream client also renders clean via format_answer_for_display.
    from src.ui.services.retrieval_service import execute_chat_query
    from src.ui.services.settings_service import AppSettings

    non_stream_client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=fake_models.embed_content,
            generate_content=fake_models.generate_content,
        )
    )
    monkeypatch.setattr(
        "src.ui.services.retrieval_service.build_gemini_client",
        lambda api_key=None: non_stream_client,
    )
    res_non_stream = execute_chat_query(
        "alpha_corpus",
        "Describe what the Hydraulic pump does.",
        settings=AppSettings(generation_model="fake-gen", embedding_model="gemini-embedding-001", embedding_dimensions=2),
        use_cache=False,
        corpora_dir=workspace["corpora_dir"],
    )
    from src.retrieval.answer import format_answer_for_display
    assert format_answer_for_display(
        res_non_stream["answer"],
        res_non_stream["citations"],
        retrieval_chunks=res_non_stream["retrieval"]["chunks"],
    ) == "Payload bays operate at [50 Hz] with external mounts."
    assert res_non_stream["citations"][0]["chunk_id"] == "manual-abc_p1_c0"
    assert any("Source 1 · manual.pdf · p. 1 · `manual-abc_p1_c0`" in cap.value for cap in at.caption)


def test_chat_has_no_intro_panel_across_existing_legacy_and_new_workspaces(tmp_path):
    workspace = _seed_workspace(tmp_path)
    # Seed legacy processed dir cleanly as ready and create a brand-new ready corpus.
    legacy_dir = workspace["legacy_dir"]
    (legacy_dir / "vector_index.json").write_text("{}", encoding="utf-8")
    (legacy_dir / "knowledge_graph.json").write_text('{"nodes": [], "edges": []}', encoding="utf-8")

    fresh = create_corpus("brand_new_workspace", workspace["corpora_dir"])
    fresh.chunks.write_text('[{"chunk_id": "fresh_p1_c0", "source": "new.pdf", "page": 1, "text": "Fresh"}]', encoding="utf-8")
    fresh.vector_index.write_text("{}", encoding="utf-8")
    fresh.knowledge_graph.write_text('{"nodes": [], "edges": []}', encoding="utf-8")

    for cid, label in [
        ("alpha_corpus", "alpha_corpus"),
        (LEGACY_CORPUS_ID, "Legacy SR-71"),
        ("brand_new_workspace", "brand_new_workspace"),
    ]:
        at = AppTest.from_file(APP_PATH, default_timeout=10)
        at.session_state["_ui_corpora_dir"] = str(workspace["corpora_dir"])
        at.session_state["_ui_legacy_dir"] = str(workspace["legacy_dir"])
        at.session_state["_ui_evaluation_dir"] = str(workspace["evaluation_dir"])
        at.session_state["active_corpus_id"] = cid
        at.session_state["active_page"] = "Chat"
        at.run()
        assert not at.exception
        rendered_md = "\n".join(el.value for el in at.markdown)
        assert f"Ask {label}" not in rendered_md
        assert "Answers cite exact retrieved passages" not in rendered_md
        assert '<div class="ol-empty">' not in rendered_md


def test_chat_historical_messages_and_sources_inspector_hide_empty_placeholders(tmp_path):
    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page="Chat")
    at.session_state["chat_histories"] = {
        "alpha_corpus": [
            {"role": "user", "content": "Explain C1, p6_c5, and SR-71.pdf_p6_c5 in the manual."},
            {
                "role": "assistant",
                "content": "The pump feeds the manifold [manual.pdf, p. 1, manual-abc_p1_c0] [C1].",
                "citations": [{"label": "C1", "source": "manual.pdf", "page": 1, "chunk_id": "manual-abc_p1_c0"}],
                "timings": {"retrieval_seconds": 0.1, "generation_seconds": 0.2, "cache_hit": True},
                "retrieval": {
                    "routing": {"selected_route": "vector_first"},
                    "relationships": [],
                    "chunks": [
                        {"chunk_id": "", "source": "", "page": None, "text": ""},
                        {
                            "chunk_id": "manual-abc_p1_c0",
                            "source": "manual.pdf",
                            "page": 1,
                            "text": "The hydraulic pump delivers pressurized fluid.",
                            "retrieved_by": ["vector"],
                        },
                    ],
                },
            },
        ]
    }
    at.run()

    assert not at.exception
    rendered_md = "\n".join(el.value for el in at.markdown)
    assert "Explain C1, p6_c5, and SR-71.pdf_p6_c5 in the manual." in rendered_md
    assert "The pump feeds the manifold." in rendered_md
    assert "[manual.pdf, p. 1]" not in rendered_md
    assert "manual-abc_p1_c0" not in rendered_md
    assert "C1:" not in rendered_md
    # Placeholder empty chunk must be skipped, leaving only clean Source 1 entry and full excerpt.
    source_captions = [c.value for c in at.caption if "Source " in c.value]
    assert len(source_captions) == 1
    assert "Source 1 · manual.pdf · p. 1 · `manual-abc_p1_c0` · [vector]" in source_captions[0]
    assert any("The hydraulic pump delivers pressurized fluid." in code.value for code in at.code)


def test_offline_experience_gating_and_recovery(tmp_path, monkeypatch):
    from src.ui.services import connectivity_service as cs

    workspace = _seed_workspace(tmp_path)
    # Add a pending chunk without embedding so Vector Index and Graph Extraction require Gemini.
    extra_chunk = {
        "chunk_id": "manual-abc_p2_c1",
        "document_id": "manual-abc",
        "source": "manual.pdf",
        "page": 2,
        "text": "Pressure relief valve opens at 3000 psi.",
    }
    chunks_path = workspace["corpus_paths"].chunks
    existing = json.loads(chunks_path.read_text(encoding="utf-8"))
    existing.append(extra_chunk)
    chunks_path.write_text(json.dumps(existing), encoding="utf-8")

    offline_status = cs._make_status(internet_available=False, gemini_available=False)
    monkeypatch.setattr(cs, "probe_connectivity", lambda: offline_status)
    cs.invalidate_connectivity_cache()

    # Local-only pages stay completely usable offline.
    for local_page in ("Dashboard", "Corpora", "Settings", "Document Ingestion", "Knowledge Graph"):
        at_local = _new_app(workspace, page=local_page)
        assert not at_local.exception

    # Chat disables new queries when offline and explains calmly.
    at_chat = _new_app(workspace, page="Chat")
    assert not at_chat.exception
    assert at_chat.chat_input[0].disabled is True
    chat_md = "\n".join(el.value for el in at_chat.markdown)
    assert "No Internet Connection" in chat_md
    assert "Connect to the internet to use this feature." in chat_md

    # Vector Index disables build when pending chunks require Gemini embeddings.
    at_vi = _new_app(workspace, page="Vector Index")
    assert not at_vi.exception
    build_btn = next(b for b in at_vi.button if b.label == "Build / Update Vector Index")
    assert build_btn.disabled is True

    # Graph Extraction disables Step 1 (Gemini) while keeping Step 2 (Build Knowledge Graph) available!
    at_ge = _new_app(workspace, page="Graph Extraction")
    assert not at_ge.exception
    ext_btn = next(b for b in at_ge.button if b.label == "Start Graph Extraction")
    kg_btn = next(b for b in at_ge.button if b.label == "Build / Rebuild Knowledge Graph")
    assert ext_btn.disabled is True
    assert kg_btn.disabled is False

    # Evaluation disables Start Evaluation Job while Inspect Reports remains usable.
    at_ev = _new_app(workspace, page="Evaluation")
    assert not at_ev.exception
    eval_btn = next(b for b in at_ev.button if b.label == "Start Evaluation Job")
    assert eval_btn.disabled is True

    # Gemini unavailable while internet is connected shows distinct Gemini service message.
    gemini_down = cs._make_status(internet_available=True, gemini_available=False)
    monkeypatch.setattr(cs, "probe_connectivity", lambda: gemini_down)
    cs.invalidate_connectivity_cache()
    at_gemini = _new_app(workspace, page="Chat")
    assert at_gemini.chat_input[0].disabled is True
    assert "Unable to reach the Gemini service. Please try again later." in "\n".join(el.value for el in at_gemini.markdown)

    # Recovery to online re-enables Chat automatically without restart.
    online_status = cs._make_status(internet_available=True, gemini_available=True)
    monkeypatch.setattr(cs, "probe_connectivity", lambda: online_status)
    cs.invalidate_connectivity_cache()
    at_gemini.run()
    assert at_gemini.chat_input[0].disabled is False


def test_document_ingestion_job_executes_offline_via_ui(tmp_path):
    workspace = _seed_workspace(tmp_path)
    new_corpus = create_corpus("ingest_demo", workspace["corpora_dir"])
    _write_pdf(
        new_corpus.documents / "test_doc.pdf",
        "The turbine compressor feeds air into the combustion chamber.",
    )

    at = _new_app(workspace, page="Document Ingestion")
    at.session_state["active_corpus_id"] = "ingest_demo"
    at.run()
    assert not at.exception

    start_btn = next(b for b in at.button if b.label == "Start Ingestion Job")
    start_btn.click()
    at.run()
    assert not at.exception

    deadline = time.time() + 5.0
    while time.time() < deadline and not new_corpus.chunks.is_file():
        time.sleep(0.05)

    assert new_corpus.chunks.is_file()
    assert new_corpus.manifest.is_file()
    assert new_corpus.page_quality_report.is_file()


def test_knowledge_graph_subgraph_payload_supports_hops():
    from src.ui.graph_canvas import build_subgraph_payload

    nodes_by_id = {
        "a": {"id": "a", "name": "Node A", "types": ["SYSTEM"], "mentions": [{}]},
        "b": {"id": "b", "name": "Node B", "types": ["COMPONENT"], "mentions": [{}]},
        "c": {"id": "c", "name": "Node C", "types": ["CONCEPT"], "mentions": [{}]},
    }
    edges = [
        {"source": "a", "target": "b", "relation": "CONTROLS", "evidence": [{}]},
        {"source": "b", "target": "c", "relation": "USES", "evidence": [{}]},
    ]

    hop1 = build_subgraph_payload("a", nodes_by_id, edges, hops=1)
    assert {n["id"] for n in hop1["nodes"]} == {"a", "b"}
    assert len(hop1["edges"]) == 1
    hop1_map = {n["id"]: n for n in hop1["nodes"]}
    assert hop1_map["a"]["hop"] == 0 and hop1_map["a"]["is_focus"] is True
    assert hop1_map["b"]["hop"] == 1

    hop2 = build_subgraph_payload("a", nodes_by_id, edges, hops=2)
    assert {n["id"] for n in hop2["nodes"]} == {"a", "b", "c"}
    assert len(hop2["edges"]) == 2
    hop2_map = {n["id"]: n for n in hop2["nodes"]}
    assert hop2_map["c"]["hop"] == 2


def test_ui_branding_uses_adaptive_rag(tmp_path):
    from src.ui.config import APP_NAME

    assert APP_NAME == "Adaptive RAG"
    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page="Dashboard")
    sidebar_md = "\n".join(el.value for el in at.sidebar.markdown)
    assert "Adaptive RAG" in sidebar_md
    assert "Adaptive GraphRAG" not in sidebar_md


def test_end_to_end_offline_pipeline_and_chat_via_services(tmp_path, monkeypatch):
    """Verify ingestion -> extraction -> graph build -> vector index -> chat offline."""
    from src.ui.services.job_manager import (
        JobManager,
        submit_graph_build_job,
        submit_graph_extraction_job,
        submit_ingestion_job,
        submit_vector_index_job,
    )
    from src.ui.services.retrieval_service import execute_chat_query

    corpora_dir = tmp_path / "corpora"
    paths = create_corpus("e2e_corpus", corpora_dir)
    _write_pdf(
        paths.documents / "hydraulic.pdf",
        "The hydraulic pump delivers pressurized fluid to the actuator manifold.",
    )

    def _fake_generate_content(**kwargs):
        config = kwargs.get("config")
        if getattr(config, "system_instruction", None):
            return SimpleNamespace(
                text=json.dumps({
                    "entities": [
                        {"name": "Hydraulic pump", "type": "TECHNOLOGY"},
                        {"name": "Actuator manifold", "type": "TECHNOLOGY"},
                    ],
                    "relationships": [
                        {
                            "source": "Hydraulic pump",
                            "relation": "DELIVERS_TO",
                            "target": "Actuator manifold",
                            "description": "Pump delivers fluid to manifold.",
                            "evidence": "The hydraulic pump delivers pressurized fluid to the actuator manifold.",
                        }
                    ],
                })
            )
        return SimpleNamespace(
            text=json.dumps({
                "answer": "The hydraulic pump delivers fluid to the actuator manifold [C1].",
                "citations": ["C1"],
            })
        )

    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            embed_content=lambda **kwargs: SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0, 0.0]) for _ in kwargs["contents"]]
            ),
            generate_content=_fake_generate_content,
            generate_content_stream=lambda **kwargs: iter([
                SimpleNamespace(
                    text=json.dumps({
                        "answer": "The hydraulic pump delivers fluid to the actuator manifold [C1].",
                        "citations": ["C1"],
                    })
                )
            ]),
        )
    )
    monkeypatch.setattr("src.ui.services.job_manager.build_gemini_client", lambda api_key=None: fake_client)
    monkeypatch.setattr("src.ui.services.retrieval_service.build_gemini_client", lambda api_key=None: fake_client)
    monkeypatch.setattr("src.graph.extractor.wait_for_request_slot", lambda: None)
    monkeypatch.setattr("src.retrieval.answer._wait_for_generation_slot", lambda: 0.0)

    settings = AppSettings(
        generation_model="fake-gen",
        embedding_model="fake-embed",
        embedding_dimensions=2,
        default_batch_size=4,
        default_request_interval=0.0,
        default_top_k=4,
    )
    manager = JobManager(max_workers=1)

    def _wait_job(jid: str) -> dict:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            snap = manager.get_job(jid, owner_session_id="e2e")
            if snap["status"] in {"completed", "failed", "cancelled"}:
                return snap
            time.sleep(0.02)
        raise AssertionError(f"Job {jid} timed out")

    try:
        j_ingest = submit_ingestion_job(
            manager,
            owner_session_id="e2e",
            corpus_id="e2e_corpus",
            input_path=paths.documents,
            chunk_size=200,
            overlap=20,
            corpora_dir=corpora_dir,
        )
        assert _wait_job(j_ingest)["status"] == "completed"
        assert paths.chunks.is_file()

        j_extract = submit_graph_extraction_job(
            manager,
            owner_session_id="e2e",
            corpus_id="e2e_corpus",
            settings=settings,
            corpora_dir=corpora_dir,
        )
        assert _wait_job(j_extract)["status"] == "completed"
        assert paths.graph_extractions.is_file()

        j_build = submit_graph_build_job(
            manager,
            owner_session_id="e2e",
            corpus_id="e2e_corpus",
            corpora_dir=corpora_dir,
        )
        build_snap = _wait_job(j_build)
        assert build_snap["status"] == "completed"
        assert build_snap["result"]["node_count"] == 2
        assert build_snap["result"]["edge_count"] == 1

        j_index = submit_vector_index_job(
            manager,
            owner_session_id="e2e",
            corpus_id="e2e_corpus",
            settings=settings,
            corpora_dir=corpora_dir,
        )
        assert _wait_job(j_index)["status"] == "completed"
        assert paths.vector_index.is_file()

        chat_res = execute_chat_query(
            "e2e_corpus",
            "What does the hydraulic pump deliver fluid to?",
            settings=settings,
            corpora_dir=corpora_dir,
        )
        assert "actuator manifold" in chat_res["answer"].lower()
        assert "hydraulic.pdf" in chat_res["answer"]
        assert paths.answer_cache.is_file()
    finally:
        manager.shutdown(wait=True)


def test_chat_ui_handles_general_rag_and_mixed_turns_with_appropriate_inspector(tmp_path, monkeypatch):
    workspace = _seed_workspace(tmp_path)
    embed_calls = []

    class _ConversationalModels:
        def embed_content(self, **kwargs):
            embed_calls.append(kwargs["contents"])
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content_stream(self, **kwargs):
            prompt = kwargs["contents"]
            if "User message:\nHow are you?" in prompt:
                payload = "I'm doing great! Ready to help with general questions or your documents."
            elif "User message:\nWhat is Gemini?" in prompt:
                payload = "Gemini is Google's family of multimodal AI models."
            elif "Explain it in simpler terms." in prompt:
                payload = json.dumps({
                    "answer": "Put simply, the hydraulic pump pushes pressurized fluid to move the manifold [C1].",
                    "citations": ["C1"],
                })
            else:
                payload = json.dumps({
                    "answer": "The hydraulic pump supplies pressurized fluid to the actuator manifold [C1].",
                    "citations": ["C1"],
                })
            yield SimpleNamespace(text=payload[:20])
            yield SimpleNamespace(text=payload[20:])

    monkeypatch.setattr(
        "src.ui.services.retrieval_service.build_gemini_client",
        lambda api_key=None: SimpleNamespace(models=_ConversationalModels()),
    )
    monkeypatch.setattr("src.retrieval.answer._wait_for_generation_slot", lambda: 0.0)

    at = _new_app(workspace, page="Chat")
    assert not at.exception

    # 1. General conversation turn -> zero embeddings/retrieval!
    at.chat_input[0].set_value("How are you?")
    at.run()
    assert not at.exception
    assert embed_calls == []

    # 2. General knowledge question -> still zero embeddings/retrieval!
    at.chat_input[0].set_value("What is Gemini?")
    at.run()
    assert not at.exception
    assert embed_calls == []

    # 3. Workspace RAG question -> triggers retrieval + preserves source attribution
    at.chat_input[0].set_value("What does the Hydraulic pump supply?")
    at.run()
    assert not at.exception
    assert len(embed_calls) == 1

    # 4. Mixed follow-up -> triggers retrieval with conversation context + general explanation
    at.chat_input[0].set_value("Explain it in simpler terms.")
    at.run()
    assert not at.exception
    assert len(embed_calls) == 2

    history = at.session_state["chat_histories"]["alpha_corpus"]
    assert [m["intent"] for m in history if m["role"] == "assistant"] == [
        "general",
        "general",
        "workspace_rag",
        "mixed",
    ]

    rendered_md = "\n".join(el.value for el in at.markdown)
    assert "I'm doing great!" in rendered_md
    assert "Google's family of multimodal AI models" in rendered_md
    assert "The hydraulic pump supplies pressurized fluid to the actuator manifold." in rendered_md
    assert "Put simply, the hydraulic pump pushes pressurized fluid to move the manifold." in rendered_md
    assert "[manual.pdf, p. 1]" not in rendered_md
    assert "manual-abc_p1_c0" not in rendered_md

    captions = "\n".join(c.value for c in at.caption)
    assert "General model response" in captions
    assert "Mixed response" in captions
    assert "Source 1 · manual.pdf · p. 1 · `manual-abc_p1_c0`" in captions


def test_sidebar_is_locked_and_persists_across_navigation(tmp_path):
    app_source = Path(APP_PATH).read_text(encoding="utf-8")
    assert 'initial_sidebar_state="locked"' in app_source

    from src.ui.theme import inject_theme  # noqa: F401
    theme_source = (Path(APP_PATH).parent / "theme.py").read_text(encoding="utf-8")
    assert "stSidebarCollapseButton" in theme_source
    assert "stExpandSidebarButton" in theme_source
    assert "collapsedControl" in theme_source

    workspace = _seed_workspace(tmp_path)
    at = _new_app(workspace, page="Dashboard")
    assert not at.exception
    sidebar_md = "\n".join(el.value for el in at.sidebar.markdown)
    assert "Adaptive RAG" in sidebar_md
    assert any(b.label == "Chat" for b in at.sidebar.button)

    # Navigate to Chat via sidebar button and confirm sidebar stays rendered cleanly.
    chat_btn = next(b for b in at.sidebar.button if b.label == "Chat")
    chat_btn.click()
    at.run()
    assert not at.exception
    assert at.session_state["active_page"] == "Chat"
    assert any(b.label == "Dashboard" for b in at.sidebar.button)


def test_chat_loading_indicator_uses_thinking_for_all_response_types(tmp_path, monkeypatch):
    import streamlit as real_st

    chat_source = (Path(APP_PATH).parent / "views" / "chat.py").read_text(encoding="utf-8")
    assert "Thinking…" in chat_source
    assert "Searching workspace evidence" not in chat_source
    assert "Searching for Evidence" not in chat_source

    spinner_texts = []
    original_spinner = real_st.spinner

    def _spy_spinner(text="In progress...", *args, **kwargs):
        spinner_texts.append(text)
        return original_spinner(text, *args, **kwargs)

    monkeypatch.setattr(real_st, "spinner", _spy_spinner)

    workspace = _seed_workspace(tmp_path)

    class _SpinnerModels:
        def embed_content(self, **kwargs):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content_stream(self, **kwargs):
            prompt = kwargs["contents"]
            if "User message:\nHow are you?" in prompt:
                payload = "Doing great!"
            else:
                payload = json.dumps({
                    "answer": "The hydraulic pump supplies the actuator manifold [C1].",
                    "citations": ["C1"],
                })
            yield SimpleNamespace(text=payload)

        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text=json.dumps({
                    "answer": "The hydraulic pump supplies pressurized fluid [C1].",
                    "citations": ["C1"],
                })
            )

    monkeypatch.setattr(
        "src.ui.services.retrieval_service.build_gemini_client",
        lambda api_key=None: SimpleNamespace(models=_SpinnerModels()),
    )
    monkeypatch.setattr("src.retrieval.answer._wait_for_generation_slot", lambda: 0.0)

    at = _new_app(workspace, page="Chat")
    assert not at.exception

    # General conversation
    at.chat_input[0].set_value("How are you?")
    at.run()
    assert not at.exception

    # Workspace RAG + Mixed follow-up
    at.chat_input[0].set_value("What does the Hydraulic pump supply?")
    at.run()
    assert not at.exception

    at.chat_input[0].set_value("Explain it in simpler terms.")
    at.run()
    assert not at.exception

    # Non-streaming client fallback
    monkeypatch.setattr(
        "src.ui.services.retrieval_service.build_gemini_client",
        lambda api_key=None: SimpleNamespace(
            models=SimpleNamespace(
                embed_content=_SpinnerModels().embed_content,
                generate_content=_SpinnerModels().generate_content,
            )
        ),
    )
    at.chat_input[0].set_value("How does the Hydraulic pump pressure behave?")
    at.run()
    assert not at.exception

    assert len(spinner_texts) == 4
    assert all(text == "Thinking…" for text in spinner_texts)


def test_chat_input_placeholder_is_workspace_agnostic(tmp_path):
    workspace = _seed_workspace(tmp_path)
    legacy_dir = workspace["legacy_dir"]
    (legacy_dir / "vector_index.json").write_text("{}", encoding="utf-8")
    (legacy_dir / "knowledge_graph.json").write_text('{"nodes": [], "edges": []}', encoding="utf-8")

    fresh = create_corpus("brand_new_workspace", workspace["corpora_dir"])
    fresh.chunks.write_text('[{"chunk_id": "fresh_p1_c0", "source": "new.pdf", "page": 1, "text": "Fresh"}]', encoding="utf-8")
    fresh.vector_index.write_text("{}", encoding="utf-8")
    fresh.knowledge_graph.write_text('{"nodes": [], "edges": []}', encoding="utf-8")

    at = _new_app(workspace, page="Chat")
    assert not at.exception
    assert at.chat_input[0].placeholder == "Enter your message…"

    for cid in (LEGACY_CORPUS_ID, "brand_new_workspace", "alpha_corpus"):
        at.sidebar.selectbox[0].set_value(cid)
        at.run()
        assert not at.exception
        assert at.chat_input[0].placeholder == "Enter your message…"
        assert f"Message {cid}" not in at.chat_input[0].placeholder
        assert "Message Legacy SR-71" not in at.chat_input[0].placeholder


def test_fresh_install_empty_state_starts_without_legacy_and_bootstraps_dirs(tmp_path):
    from src.ui.services.corpus_manager import discover_corpora

    fresh_corpora = tmp_path / "data" / "corpora"
    empty_legacy = tmp_path / "data" / "processed"
    empty_legacy.mkdir(parents=True, exist_ok=True)
    fresh_eval = tmp_path / "data" / "evaluation"

    at = AppTest.from_file(APP_PATH, default_timeout=10)
    at.session_state["_ui_corpora_dir"] = str(fresh_corpora)
    at.session_state["_ui_legacy_dir"] = str(empty_legacy)
    at.session_state["_ui_evaluation_dir"] = str(fresh_eval)
    at.run()

    assert not at.exception
    # Directories are automatically created without injecting sample workspaces or Legacy SR-71.
    assert fresh_corpora.is_dir()
    assert (fresh_eval / "results").is_dir()
    assert discover_corpora(fresh_corpora, include_legacy=True, legacy_dir=empty_legacy) == []

    # Empty first-run welcome state is shown on Dashboard.
    dash_md = "\n".join(el.value for el in at.markdown)
    assert "Welcome to Adaptive RAG" in dash_md
    assert "Create a workspace and upload PDF documents" in dash_md
    assert "Legacy SR-71" not in dash_md
    assert any("No workspaces" in cap.value for cap in at.sidebar.caption)

    # Clicking Create Workspace transitions cleanly to Corpora and lets user create workspaces.
    next(b for b in at.button if b.label == "Create Workspace").click()
    at.run()
    assert not at.exception
    assert at.session_state["active_page"] == "Corpora"
