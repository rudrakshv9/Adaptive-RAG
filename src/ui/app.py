"""Streamlit entry point for Adaptive RAG."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.ui.config import APP_NAME
from src.ui.services.corpus_manager import ensure_workspace_directories
from src.ui.views import (
    chat,
    corpora,
    dashboard,
    document_ingestion,
    evaluation,
    graph_extraction,
    knowledge_graph,
    settings,
    vector_index,
)
from src.ui.shell import render_sidebar
from src.ui.theme import inject_theme
from src.ui.ui_kit import get_workspace_dirs


st.set_page_config(
    page_title=APP_NAME,
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="locked",
)

PAGE_RENDERERS = {
    "Dashboard": dashboard.render,
    "Document Ingestion": document_ingestion.render,
    "Vector Index": vector_index.render,
    "Graph Extraction": graph_extraction.render,
    "Knowledge Graph": knowledge_graph.render,
    "Chat": chat.render,
    "Evaluation": evaluation.render,
    "Corpora": corpora.render,
    "Settings": settings.render,
}


def main() -> None:
    corpora_dir, _, evaluation_dir = get_workspace_dirs()
    ensure_workspace_directories(corpora_dir=corpora_dir, evaluation_dir=evaluation_dir)
    inject_theme()
    selected_page = render_sidebar()
    renderer = PAGE_RENDERERS.get(selected_page)
    if renderer is not None:
        renderer()
    else:
        st.title(selected_page)
        st.error(f"Unknown page route: {selected_page}")


if __name__ == "__main__":
    main()
