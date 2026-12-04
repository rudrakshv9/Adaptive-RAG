"""Design tokens and shared configuration for Adaptive RAG."""

from pathlib import Path
from types import SimpleNamespace

APP_NAME = "Adaptive RAG"
APP_VERSION = "0.3.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LEGACY_CORPUS_ID = "__legacy_sr71__"
LEGACY_CORPUS_LABEL = "Legacy SR-71"

LEGACY_PATHS = SimpleNamespace(
    chunks=PROJECT_ROOT / "data" / "processed" / "chunks.json",
    vector_index=PROJECT_ROOT / "data" / "processed" / "vector_index.json",
    knowledge_graph=PROJECT_ROOT / "data" / "processed" / "knowledge_graph.json",
    answer_cache=PROJECT_ROOT / "data" / "processed" / "answer_cache.json",
)

COLORS = {
    "background": "#FFFFFF",
    "text": "#000000",
    "secondary": "#525252",
    "muted": "#737373",
    "subtle": "#A3A3A3",
    "soft_bg": "#FAFAFA",
    "input_bg": "#F5F5F5",
    "border": "#E5E5E5",
    "border_strong": "#D4D4D4",
    "dark_surface": "#171717",
    "dark_surface_text": "#FFFFFF",
    "success": "#16A34A",
    "warning": "#D97706",
    "error": "#DC2626",
}


def hex_rgba(hex_color: str, alpha: float) -> str:
    """Convert `#RRGGBB` design token into an `rgba(r, g, b, alpha)` string."""
    cleaned = hex_color.lstrip("#")
    r, g, b = (int(cleaned[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"
