"""Chat page: clean conversational experience with collapsible source & retrieval traces."""

from __future__ import annotations

import streamlit as st

from src.retrieval.answer import GenerationRequestError, format_answer_for_display
from src.ui.services.connectivity_service import (
    classify_and_format_error,
    get_connectivity_status,
)
from src.ui.services.retrieval_service import (
    check_corpus_retrieval_readiness,
    execute_chat_query,
)
from src.ui.services.session_service import (
    append_chat_message,
    clear_chat_history,
    get_chat_history,
)
from src.ui.services.settings_service import get_environment_status, get_settings
from src.ui.ui_kit import (
    callout,
    empty_banner,
    get_active_corpus,
    get_workspace_dirs,
    hairline_list,
    page_header,
)


def _render_evidence_drawer(message: dict) -> None:
    timings = message.get("timings") or {}
    retrieval = message.get("retrieval") or {}
    routing = retrieval.get("routing") or {}
    relationships = retrieval.get("relationships") or []
    valid_chunks = [
        chunk
        for chunk in (retrieval.get("chunks") or [])
        if isinstance(chunk, dict)
        and (chunk.get("source") or chunk.get("chunk_id") or (chunk.get("text") or "").strip())
    ]
    intent = str(message.get("intent") or routing.get("intent") or "workspace_rag")

    if intent == "general" or valid_chunks or relationships or routing or timings:
        with st.expander("Sources & retrieval inspector", expanded=False):
            if intent == "general":
                st.caption("General model response · Answered directly by Gemini · No document sources used")
                hairline_list([
                    ("Mode", "General model response"),
                    ("Document sources", "None used"),
                    ("Generation time", f"{timings.get('generation_seconds', 0.0):.2f}s"),
                    ("Answer cache", "Hit" if timings.get("cache_hit") else "Miss"),
                ])
                return

            if intent == "mixed":
                st.caption(
                    "Mixed response · Workspace-specific claims are grounded in the retrieved document "
                    "sources below; general explanations or comparisons use model knowledge and are not "
                    "attributed to workspace files."
                )

            for idx, chunk in enumerate(valid_chunks, start=1):
                via = ", ".join(chunk.get("retrieved_by") or [])
                source = chunk.get("source") or "Unknown source"
                page = chunk.get("page")
                page_str = f"p. {page}" if page is not None else "p. —"
                chunk_id = chunk.get("chunk_id") or "—"
                via_suffix = f" · [{via}]" if via else ""
                st.caption(f"Source {idx} · {source} · {page_str} · `{chunk_id}`{via_suffix}")
                excerpt = (chunk.get("text") or "").strip()
                if excerpt:
                    st.code(excerpt[:600], language="text")

            if relationships:
                st.markdown("**Graph relationships**")
                for rel in relationships:
                    st.markdown(f"- `{rel.get('source')}` — `{rel.get('relation')}` → `{rel.get('target')}`")

            if routing or timings:
                route_label = (
                    f"{routing.get('selected_route', '—')} (mixed)"
                    if intent == "mixed"
                    else str(routing.get("selected_route", "—"))
                )
                hairline_list([
                    ("Route", route_label),
                    ("Retrieval time", f"{timings.get('retrieval_seconds', 0.0):.2f}s"),
                    ("Generation time", f"{timings.get('generation_seconds', 0.0):.2f}s"),
                    ("Answer cache", "Hit" if timings.get("cache_hit") else "Miss"),
                ])


def render() -> None:
    corpora_dir, legacy_dir, _ = get_workspace_dirs()
    corpus = get_active_corpus()
    settings = get_settings()
    env_status = get_environment_status()
    conn = get_connectivity_status()

    if corpus is None:
        page_header("Chat", "Ask grounded questions across your workspace documents and graph.")
        empty_banner("No workspace selected", "Create or select a workspace first.", action_label="Open Corpora", target_page="Corpora")
        return

    readiness = check_corpus_retrieval_readiness(corpus["name"], corpora_dir, legacy_dir=legacy_dir)
    page_header(
        "Chat",
        "Ask questions grounded in your documents and knowledge graph.",
        meta=f"{corpus['display_name']} · {settings.generation_model}",
    )

    if not readiness["ready"]:
        empty_banner(
            f"Workspace '{corpus['display_name']}' is not ready for chat",
            "Complete the missing artifacts first: " + ", ".join(readiness["missing"]),
            action_label="Open Dashboard",
            target_page="Dashboard",
            key="chat_goto_dash",
        )
        return

    if not env_status["api_key_configured"]:
        callout("No Gemini API key detected. Configure credentials in Settings before querying.", tone="warning")
    if not conn.can_use_gemini:
        callout(f"{conn.label} — {conn.message}", tone="warning" if conn.state == "offline" else "error")

    with st.expander("Chat & retrieval options", expanded=False):
        c1, c2, c3 = st.columns([1.2, 1.4, 1], vertical_alignment="bottom")
        with c1:
            top_k = st.number_input("Context Top-K", min_value=1, max_value=20, value=int(settings.default_top_k), key=f"chat_top_k_{corpus['name']}")
        with c2:
            use_cache = st.checkbox("Use Answer Cache", value=bool(settings.use_answer_cache), key=f"chat_use_cache_{corpus['name']}")
        with c3:
            if st.button("Clear Thread", key=f"chat_clear_{corpus['name']}", width="stretch"):
                clear_chat_history(corpus["name"])
                st.rerun()

    history = get_chat_history(corpus["name"])

    for message in history:
        with st.chat_message(message["role"]):
            content = (
                format_answer_for_display(
                    message["content"],
                    message.get("citations"),
                    retrieval_chunks=(message.get("retrieval") or {}).get("chunks"),
                )
                if message["role"] == "assistant"
                else message["content"]
            )
            st.markdown(content)
            if message["role"] == "assistant":
                _render_evidence_drawer(message)

    prompt_disabled = not conn.can_use_gemini
    placeholder = (
        "Enter your message…"
        if not prompt_disabled
        else (conn.message or "Connect to the internet to use this feature.")
    )
    prompt = st.chat_input(placeholder, key=f"chat_input_{corpus['name']}", disabled=prompt_disabled)
    if not prompt or not prompt.strip():
        return
    if not conn.can_use_gemini:
        st.error(conn.message)
        return

    user_text = prompt.strip()
    append_chat_message(corpus["name"], {"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        stream_placeholder = st.empty()
        streamed_parts: list[str] = []

        def _on_delta(delta: str) -> None:
            streamed_parts.append(delta)
            live_display = format_answer_for_display(
                "".join(streamed_parts),
                streaming=True,
            )
            stream_placeholder.markdown(live_display + " ▌")

        with st.spinner("Thinking…"):
            try:
                result = execute_chat_query(
                    corpus["name"],
                    user_text,
                    settings=settings,
                    top_k=int(top_k),
                    use_cache=bool(use_cache),
                    conversation_history=history[-8:],
                    stream_callback=_on_delta,
                    corpora_dir=corpora_dir,
                    legacy_dir=legacy_dir,
                )
            except GenerationRequestError as error:
                stream_placeholder.empty()
                friendly_msg, is_conn = classify_and_format_error(error)
                st.error(friendly_msg if is_conn else f"Generation request failed: {friendly_msg}")
                if not is_conn:
                    st.caption(f"Timings: {error.timings}")
                return
            except Exception as error:
                stream_placeholder.empty()
                friendly_msg, _ = classify_and_format_error(error)
                st.error(friendly_msg)
                return

        display_answer = format_answer_for_display(
            result["answer"],
            result.get("citations"),
            retrieval_chunks=(result.get("retrieval") or {}).get("chunks"),
        )
        stream_placeholder.markdown(display_answer)
        assistant_record = {
            "role": "assistant",
            "content": display_answer,
            "citations": result["citations"],
            "intent": result.get("intent", "workspace_rag"),
            "timings": result["timings"],
            "retrieval": result["retrieval"],
        }
        append_chat_message(corpus["name"], assistant_record)
        _render_evidence_drawer(assistant_record)
