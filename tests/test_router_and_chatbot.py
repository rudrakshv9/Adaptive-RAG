import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.retrieval import answer as answer_module
from src.retrieval.router import (
    INTENT_GENERAL,
    INTENT_MIXED,
    INTENT_WORKSPACE_RAG,
    build_workspace_profile,
    classify_query_intent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SR71_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.json"
SR71_GRAPH_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_graph.json"


def _sr71_profile():
    if SR71_CHUNKS_PATH.is_file() and SR71_GRAPH_PATH.is_file():
        chunks = json.loads(SR71_CHUNKS_PATH.read_text(encoding="utf-8"))
        graph = json.loads(SR71_GRAPH_PATH.read_text(encoding="utf-8"))
        return build_workspace_profile(chunks=chunks, graph=graph)

    # Self-contained fallback fixture so tests pass cleanly on a fresh public clone without data/processed/.
    chunks = [
        {
            "chunk_id": "SR-71.pdf_p6_c5",
            "source": "SR-71.pdf",
            "page": 6,
            "text": (
                "The SR-71 aircraft (models SR-71A and SR-71B used for training) has a length of 107 ft 5 in. "
                "The inlet spike and forward bypass doors are controlled by DAFICS. J58 engines provide thrust."
            ),
        },
        {
            "chunk_id": "SR-71.pdf_p8_c9",
            "source": "SR-71.pdf",
            "page": 8,
            "text": (
                "NASA Dryden studied storing approximately 2700 lbm of N2O oxidizer in nose and chine payload bays "
                "using a payload capacity drag profile."
            ),
        },
        {
            "chunk_id": "SR-71.pdf_p16_c22",
            "source": "SR-71.pdf",
            "page": 16,
            "text": (
                "Preliminary performance analysis of the SR-71 flight-test acceleration and external payload launch platform."
            ),
        },
    ]
    graph = {
        "nodes": [
            {"id": "SR-71", "name": "SR-71", "aliases": ["SR-71A", "SR-71B"]},
            {"id": "DAFICS", "name": "DAFICS", "aliases": []},
            {"id": "J58", "name": "J58", "aliases": []},
            {"id": "NASA Dryden", "name": "NASA Dryden Flight Research Center", "aliases": []},
            {"id": "N2O", "name": "N2O", "aliases": ["nitrous oxide"]},
            {"id": "inlet spike", "name": "inlet spike", "aliases": []},
        ],
        "edges": [],
    }
    return build_workspace_profile(chunks=chunks, graph=graph)


class _StrictTrackingRetriever:
    """Minimal retriever that records retrieve() calls and resolves chunk_by_id cleanly."""

    def __init__(self, chunks, *, graph=None, forbid_retrieve=False):
        self.chunks = list(chunks)
        self.graph = graph or {"nodes": [], "edges": []}
        self.chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.forbid_retrieve = forbid_retrieve
        self.retrieve_queries = []

    def retrieve(self, query, graph_top_k=5, final_top_k=8):
        if self.forbid_retrieve:
            raise AssertionError(f"retrieve() must NOT be called for general query: {query!r}")
        self.retrieve_queries.append(query)
        return {
            "chunks": [
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "page": c["page"],
                    "text": c["text"],
                    "score": 0.9,
                    "retrieved_by": ["vector"],
                }
                for c in self.chunks[:final_top_k]
            ],
            "relationships": [],
            "routing": {"selected_route": "vector_first"},
        }


def test_router_distinguishes_general_rag_and_mixed_against_real_sr71_workspace():
    profile = _sr71_profile()

    # General greetings, chit-chat, and unrelated conceptual questions
    for query in [
        "Hello.",
        "Hi, how are you?",
        "What is Gemini?",
        "What is machine learning?",
        "Explain neural networks.",
        "Thank you.",
        "Who developed Python?",
        "What is an aircraft?",
        "What is the speed of light?",
        "How do commercial aircraft fly?",
    ]:
        decision = classify_query_intent(query, workspace_profile=profile)
        assert decision.intent == INTENT_GENERAL, f"Expected general for {query!r}, got {decision}"
        assert decision.needs_retrieval is False
        assert decision.allow_general_knowledge is True

    # Genuine SR-71 workspace queries (answerable and out-of-scope abstention queries)
    for query in [
        "What is the SR-71?",
        "Which aircraft were used for training?",
        "What does the document say about its payload capacity?",
        "What was the exact procurement cost of the proposed N2O storage system?",
        "What measured flight-test acceleration time did an operational SR-71 achieve while carrying the proposed payload?",
    ]:
        decision = classify_query_intent(query, workspace_profile=profile)
        assert decision.intent == INTENT_WORKSPACE_RAG, f"Expected workspace_rag for {query!r}, got {decision}"
        assert decision.needs_retrieval is True
        assert decision.allow_general_knowledge is False

    # Direct mixed query combining SR-71 entity + modern comparison
    mixed_direct = classify_query_intent(
        "How does the SR-71 compare with modern aircraft?",
        workspace_profile=profile,
    )
    assert mixed_direct.intent == INTENT_MIXED
    assert mixed_direct.needs_retrieval is True
    assert mixed_direct.allow_general_knowledge is True


def test_router_uses_conversation_history_for_followups_and_topic_switches():
    profile = _sr71_profile()

    # Workspace history -> factual follow-up stays workspace_rag and rewrites query with SR-71
    sr71_history = [
        {"role": "user", "content": "What is the SR-71?"},
        {"role": "assistant", "content": "The SR-71 is a supersonic aircraft.", "intent": "workspace_rag"},
        {"role": "user", "content": "What was it used for?"},
        {"role": "assistant", "content": "It was evaluated as a launch platform.", "intent": "workspace_rag"},
    ]
    length_followup = classify_query_intent(
        "What was its length?",
        conversation_history=sr71_history,
        workspace_profile=profile,
    )
    assert length_followup.intent == INTENT_WORKSPACE_RAG
    assert "SR-71" in length_followup.resolved_query

    # Workspace multi-turn -> simplification / comparison becomes mixed and keeps SR-71 anchor
    simple_followup = classify_query_intent(
        "Explain it in simpler terms.",
        conversation_history=sr71_history,
        workspace_profile=profile,
    )
    assert simple_followup.intent == INTENT_MIXED
    assert "SR-71" in simple_followup.resolved_query

    compare_followup = classify_query_intent(
        "How does it compare with modern aircraft?",
        conversation_history=sr71_history,
        workspace_profile=profile,
    )
    assert compare_followup.intent == INTENT_MIXED
    assert "SR-71" in compare_followup.resolved_query

    # General conversation -> general follow-up stays general without triggering retrieval
    gemini_history = [
        {"role": "user", "content": "What is Gemini?"},
        {"role": "assistant", "content": "Gemini is a family of AI models.", "intent": "general"},
    ]
    dev_followup = classify_query_intent(
        "Who developed it?",
        conversation_history=gemini_history,
        workspace_profile=profile,
    )
    assert dev_followup.intent == INTENT_GENERAL
    assert dev_followup.needs_retrieval is False

    # Explicit new workspace entity overrides general history cleanly
    switch_to_rag = classify_query_intent(
        "What is the SR-71?",
        conversation_history=gemini_history,
        workspace_profile=profile,
    )
    assert switch_to_rag.intent == INTENT_WORKSPACE_RAG


def test_general_conversation_skips_retrieval_streams_and_caches_separately(monkeypatch, tmp_path):
    monkeypatch.setattr(answer_module, "_wait_for_generation_slot", lambda: 0.0)
    chunks = [
        {"chunk_id": "SR-71.pdf_p6_c5", "source": "SR-71.pdf", "page": 6, "text": "SR-71 is 107 ft 5 in long."}
    ]
    graph = {"nodes": [{"id": "n1", "name": "SR-71", "aliases": []}], "edges": []}
    retriever = _StrictTrackingRetriever(chunks, graph=graph, forbid_retrieve=True)
    cache_path = tmp_path / "answer_cache.json"

    class _ChatModels:
        def __init__(self):
            self.calls = []
            self.stream_calls = 0

        def _build_reply(self, prompt_text: str) -> str:
            if "Recent conversation:" in prompt_text and "Gemini" in prompt_text:
                return "Google DeepMind developed Gemini."
            if "Gemini" in prompt_text:
                return "Gemini is Google's multimodal AI model family."
            return "I am doing well, thanks for asking! How can I help you today?"

        def generate_content_stream(self, **kwargs):
            self.stream_calls += 1
            self.calls.append(kwargs["contents"])
            text = self._build_reply(kwargs["contents"])
            yield SimpleNamespace(text=text[:18])
            yield SimpleNamespace(text=text[18:])

        def generate_content(self, **kwargs):
            self.calls.append(kwargs["contents"])
            return SimpleNamespace(text=self._build_reply(kwargs["contents"]))

    client = SimpleNamespace(models=_ChatModels())

    # 1. Greeting: no retrieval, streamed text, zero fabricated sources
    streamed = []
    res_hi = answer_module.answer_question(
        "How are you?",
        client=client,
        retriever=retriever,
        enable_routing=True,
        stream_callback=streamed.append,
        use_cache=True,
        cache_path=cache_path,
    )
    assert res_hi["intent"] == INTENT_GENERAL
    assert res_hi["citations"] == []
    assert res_hi["retrieval"]["chunks"] == []
    assert res_hi["timings"]["retrieval_seconds"] == 0.0
    assert "".join(streamed) == res_hi["answer"]
    assert "doing well" in res_hi["answer"]

    # 2. General tech + contextual follow-up
    res_gem = answer_module.answer_question(
        "What is Gemini?",
        client=client,
        retriever=retriever,
        enable_routing=True,
        use_cache=True,
        cache_path=cache_path,
    )
    assert res_gem["intent"] == INTENT_GENERAL
    assert "Gemini" in res_gem["answer"]

    history = [
        {"role": "user", "content": "What is Gemini?"},
        {"role": "assistant", "content": res_gem["answer"], "intent": INTENT_GENERAL},
    ]
    res_who = answer_module.answer_question(
        "Who developed it?",
        client=client,
        retriever=retriever,
        conversation_history=history,
        enable_routing=True,
        use_cache=True,
        cache_path=cache_path,
    )
    assert res_who["intent"] == INTENT_GENERAL
    assert "Google DeepMind" in res_who["answer"]
    assert res_who["citations"] == []

    # 3. Cached hit reuses general response without extra model call
    calls_before = len(client.models.calls)
    cached_streamed = []
    res_gem_cached = answer_module.answer_question(
        "What is Gemini?",
        client=client,
        retriever=retriever,
        enable_routing=True,
        stream_callback=cached_streamed.append,
        use_cache=True,
        cache_path=cache_path,
    )
    assert res_gem_cached["timings"]["cache_hit"] is True
    assert len(client.models.calls) == calls_before
    assert "".join(cached_streamed) == res_gem_cached["answer"] == res_gem["answer"]
    assert res_gem_cached["intent"] == INTENT_GENERAL


def test_mixed_and_rag_routes_ground_evidence_and_preserve_abstention(monkeypatch, tmp_path):
    monkeypatch.setattr(answer_module, "_wait_for_generation_slot", lambda: 0.0)
    chunks = [
        {
            "chunk_id": "SR-71.pdf_p6_c5",
            "source": "SR-71.pdf",
            "page": 6,
            "text": "The SR-71 is 107 ft 5 in long with storage bays underneath.",
        }
    ]
    graph = {"nodes": [{"id": "sr71", "name": "SR-71", "aliases": []}], "edges": []}
    retriever = _StrictTrackingRetriever(chunks, graph=graph)
    cache_path = tmp_path / "answer_cache.json"

    class _HybridModels:
        def __init__(self):
            self.prompts = []

        def _build_json(self, prompt: str) -> str:
            self.prompts.append(prompt)
            if "insufficient" in prompt and "procurement cost" in prompt.lower():
                return json.dumps({
                    "answer": "The supplied evidence is insufficient to answer this question.",
                    "citations": [],
                })
            if "Recent conversation:" in prompt and "simpler terms" in prompt.lower():
                return json.dumps({
                    "answer": (
                        "In simple terms, the SR-71 is a long high-speed plane [C1]. "
                        "Modern jets often focus more on stealth electronics."
                    ),
                    "citations": ["C1"],
                })
            return json.dumps({
                "answer": "The SR-71 is 107 ft 5 in long [C1].",
                "citations": ["C1"],
            })

        def generate_content_stream(self, **kwargs):
            text = self._build_json(kwargs["contents"])
            yield SimpleNamespace(text=text[:30])
            yield SimpleNamespace(text=text[30:])

        def generate_content(self, **kwargs):
            return SimpleNamespace(text=self._build_json(kwargs["contents"]))

    client = SimpleNamespace(models=_HybridModels())

    # 1. Grounded SR-71 RAG query
    rag_res = answer_module.answer_question(
        "What is the SR-71?",
        client=client,
        retriever=retriever,
        enable_routing=True,
        use_cache=True,
        cache_path=cache_path,
    )
    assert rag_res["intent"] == INTENT_WORKSPACE_RAG
    assert rag_res["citations"][0]["chunk_id"] == "SR-71.pdf_p6_c5"
    assert retriever.retrieve_queries == ["What is the SR-71?"]

    # 2. Mixed follow-up ("Explain it in simpler terms.") resolves SR-71 for retrieval & combines general explanation
    history = [
        {"role": "user", "content": "What is the SR-71?"},
        {"role": "assistant", "content": "The SR-71 is 107 ft 5 in long.", "intent": "workspace_rag", "retrieval": rag_res["retrieval"]},
    ]
    mixed_res = answer_module.answer_question(
        "Explain it in simpler terms.",
        client=client,
        retriever=retriever,
        conversation_history=history,
        enable_routing=True,
        use_cache=True,
        cache_path=cache_path,
    )
    assert mixed_res["intent"] == INTENT_MIXED
    assert "SR-71" in retriever.retrieve_queries[-1]
    assert mixed_res["citations"][0]["chunk_id"] == "SR-71.pdf_p6_c5"
    assert mixed_res["retrieval"]["routing"]["general_knowledge_used"] is True
    assert mixed_res["retrieval"]["routing"]["document_sources_used"] is True
    assert answer_module.format_answer_for_display(
        mixed_res["answer"],
        mixed_res["citations"],
        retrieval_chunks=mixed_res["retrieval"]["chunks"],
    ) == "In simple terms, the SR-71 is a long high-speed plane. Modern jets often focus more on stealth electronics."

    # 3. Unsupported workspace question still abstains properly
    abstain_res = answer_module.answer_question(
        "What was the exact procurement cost of the proposed SR-71 payload system?",
        client=client,
        retriever=retriever,
        enable_routing=True,
        use_cache=False,
        cache_path=cache_path,
    )
    assert abstain_res["intent"] == INTENT_WORKSPACE_RAG
    assert abstain_res["answer"] == "The supplied evidence is insufficient to answer this question."
    assert abstain_res["citations"] == []
