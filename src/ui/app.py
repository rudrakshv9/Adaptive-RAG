"""Local Streamlit chat demo for the indexed document."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from google import genai
from src.retrieval.answer import answer_question
from src.retrieval.hybrid import HybridRetriever


@st.cache_resource(show_spinner="Loading the retrieval system…")
def load_retrieval_system():
    """Load one API client and retriever for this local Streamlit process."""
    client = genai.Client()
    retriever = HybridRetriever(client=client)
    return client, retriever


def show_sources(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for index, citation in enumerate(citations, start=1):
            label = citation.get("label", f"C{index}")
            st.markdown(
                f"**[{label}]** {citation.get('source', 'Unknown source')}, "
                f"page {citation.get('page', 'unknown')}  \n"
                f"Chunk: `{citation.get('chunk_id', 'unknown')}`"
            )


def show_timings(timings: dict) -> None:
    retrieval = timings.get("retrieval_seconds", 0.0)
    generation = timings.get("generation_seconds", 0.0)
    request = timings.get("model_request_seconds", 0.0)
    pacing = timings.get("request_pacing_seconds", 0.0)
    retries = timings.get("retry_wait_seconds", 0.0)
    cache_hit = timings.get("cache_hit", False)
    st.caption(
        f"Retrieval {retrieval:.2f}s · generation {generation:.2f}s "
        f"(model {request:.2f}s, pacing {pacing:.2f}s, retries {retries:.2f}s) "
        f"· attempts {timings.get('generation_attempts', 0)} "
        f"· answer cache {'hit' if cache_hit else 'miss'}"
    )


st.set_page_config(page_title="Adaptive RAG", page_icon="🔎", layout="centered")
st.title("Adaptive RAG")
st.caption("Ask questions about the indexed SR-71 technical document.")

with st.sidebar:
    st.subheader("Demo settings")
    use_cache = st.checkbox("Cache repeated answers", value=True)
    st.caption("Repeated questions still run retrieval; the answer cache skips generation.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

try:
    client, retriever = load_retrieval_system()
except Exception as exc:
    st.error(
        "Could not load the retrieval system. Check that the processed chunks, "
        "vector index, and knowledge graph exist, and that GEMINI_API_KEY is set."
    )
    st.caption(str(exc))
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("citations", []))
            show_timings(message.get("timings", {}))

question = st.chat_input("Ask a question about the document…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        streamed_parts: list[str] = []

        def stream_answer(part: str) -> None:
            streamed_parts.append(part)
            answer_placeholder.markdown("".join(streamed_parts))

        try:
            with st.spinner("Finding evidence and preparing an answer…"):
                result = answer_question(
                    question,
                    client=client,
                    retriever=retriever,
                    context_top_k=8,
                    stream_callback=stream_answer,
                    use_cache=use_cache,
                )
            answer_placeholder.markdown(result["answer"])
            show_sources(result.get("citations", []))
            show_timings(result.get("timings", {}))
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result.get("citations", []),
                    "timings": result.get("timings", {}),
                }
            )
        except Exception as exc:
            answer_placeholder.empty()
            st.error("The answer could not be generated. Please try again.")
            st.caption(str(exc))
