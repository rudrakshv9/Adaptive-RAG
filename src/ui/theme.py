"""Minimalist Ollama-inspired monochrome design system stylesheet."""

from __future__ import annotations

import streamlit as st

from src.ui.config import COLORS, hex_rgba


def inject_theme() -> None:
    """Inject the unified strict black-and-white design system stylesheet."""
    header_bg = hex_rgba(COLORS["background"], 0.92)
    focus_border = COLORS["text"]
    note_success_bg = hex_rgba(COLORS["success"], 0.06)
    note_warning_bg = hex_rgba(COLORS["warning"], 0.06)
    note_error_bg = hex_rgba(COLORS["error"], 0.06)

    st.markdown(
        f"""
        <style>
        :root {{
            --bg: {COLORS["background"]};
            --text: {COLORS["text"]};
            --secondary: {COLORS["secondary"]};
            --muted: {COLORS["muted"]};
            --subtle: {COLORS["subtle"]};
            --soft: {COLORS["soft_bg"]};
            --input: {COLORS["input_bg"]};
            --border: {COLORS["border"]};
            --border-strong: {COLORS["border_strong"]};
            --dark: {COLORS["dark_surface"]};
            --dark-text: {COLORS["dark_surface_text"]};
            --success: {COLORS["success"]};
            --warning: {COLORS["warning"]};
            --error: {COLORS["error"]};
        }}

        html, body, [class*="css"] {{
            font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            color: var(--text);
            -webkit-font-smoothing: antialiased;
        }}

        .stApp {{
            background-color: var(--bg);
            color: var(--text);
        }}

        [data-testid="stHeader"] {{
            background: {header_bg};
            backdrop-filter: blur(8px);
            border-bottom: 1px solid var(--border);
            height: 2.5rem;
        }}

        [data-testid="stAppDeployButton"] {{
            display: none !important;
        }}

        [data-testid="stMainBlockContainer"] {{
            max-width: 960px;
            margin: 0 auto;
            padding: 3.4rem 2.25rem 4.5rem 2.25rem;
        }}

        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {{
            gap: 1.15rem;
        }}

        /* Typography: understated weights, calm scale */
        h1, h2, h3, h4 {{
            color: var(--text) !important;
            letter-spacing: -0.025em;
        }}

        h1 {{
            font-family: "SF Pro Rounded", "SF Pro Display", ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
            font-size: 2rem !important;
            font-weight: 550 !important;
            line-height: 1.18 !important;
            margin: 0 !important;
            padding: 0 !important;
        }}

        [data-testid="stHeadingWithActionElements"] {{
            margin-bottom: -0.55rem !important;
        }}

        [data-testid="stHeadingWithActionElements"] a {{
            display: none !important;
        }}

        h2 {{
            font-size: 1.25rem !important;
            font-weight: 550 !important;
            margin: 0.5rem 0 0.25rem 0 !important;
        }}

        h3 {{
            font-size: 1rem !important;
            font-weight: 550 !important;
            margin: 0.25rem 0 !important;
        }}

        p, li {{
            color: var(--secondary);
            font-size: 0.92rem;
            line-height: 1.6;
        }}

        [data-testid="stMarkdownContainer"] p:last-child {{
            margin-bottom: 0;
        }}

        label, [data-testid="stWidgetLabel"] p {{
            color: var(--text) !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
        }}

        [data-testid="stWidgetLabel"] {{
            margin-bottom: 0.3rem !important;
        }}

        [data-testid="stCaptionContainer"] p {{
            color: var(--muted) !important;
            font-size: 0.8rem !important;
            line-height: 1.45 !important;
        }}

        code {{
            background: var(--soft);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 0.08rem 0.38rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82em;
        }}

        /* Minimal monochrome sidebar — permanently expanded on desktop */
        [data-testid="stSidebar"] {{
            background-color: var(--bg);
            border-right: 1px solid var(--border);
            min-width: 232px !important;
            max-width: 244px !important;
        }}

        @media (min-width: 768px) {{
            [data-testid="stSidebar"],
            [data-testid="stSidebar"][aria-expanded="false"] {{
                min-width: 232px !important;
                max-width: 244px !important;
                width: 244px !important;
                transform: none !important;
                margin-left: 0 !important;
                visibility: visible !important;
                display: flex !important;
            }}

            [data-testid="stSidebarCollapseButton"],
            [data-testid="stExpandSidebarButton"],
            [data-testid="collapsedControl"],
            button[aria-label="Close sidebar navigation"],
            button[aria-label="Open sidebar navigation"] {{
                display: none !important;
                visibility: hidden !important;
                pointer-events: none !important;
            }}
        }}

        [data-testid="stSidebar"] > div:first-child {{
            padding: 1.15rem 0.9rem 1.25rem 0.9rem;
        }}

        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.25rem;
        }}

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
            margin-bottom: 0 !important;
        }}

        .ol-brand {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.2rem 0.45rem 0.85rem 0.45rem;
            margin-bottom: 0.35rem;
        }}

        .ol-brand-name {{
            color: var(--text);
            font-family: "SF Pro Rounded", "SF Pro Display", ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 0.98rem;
            font-weight: 600;
            letter-spacing: -0.02em;
        }}

        .ol-brand-ver {{
            color: var(--muted);
            font-size: 0.72rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }}

        .ol-sb-divider {{
            height: 1px;
            background: var(--border);
            margin: 0.65rem 0.35rem;
        }}

        [data-testid="stSidebar"] .stButton {{
            margin: 0 !important;
        }}

        [data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            min-height: 2.15rem;
            height: 2.15rem;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.25rem 0.8rem;
            border-radius: 9999px;
            border: 1px solid transparent;
            background: transparent;
            color: var(--secondary) !important;
            font-size: 0.86rem;
            font-weight: 450;
            box-shadow: none !important;
            transition: background 0.12s ease, color 0.12s ease;
        }}

        [data-testid="stSidebar"] .stButton > button > div,
        [data-testid="stSidebar"] .stButton > button span {{
            justify-content: flex-start !important;
            text-align: left !important;
            color: inherit !important;
        }}

        [data-testid="stSidebar"] .stButton > button p {{
            text-align: left !important;
            color: inherit !important;
            font-size: 0.86rem !important;
            margin: 0 !important;
        }}

        [data-testid="stSidebar"] .stButton > button:hover {{
            background: var(--soft) !important;
            color: var(--text) !important;
            border-color: transparent !important;
        }}

        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: var(--input) !important;
            border-color: transparent !important;
            color: var(--text) !important;
            font-weight: 550;
        }}

        [data-testid="stSidebar"] .stButton > button[kind="primary"] p,
        [data-testid="stSidebar"] .stButton > button[kind="primary"] span {{
            color: var(--text) !important;
            font-weight: 550 !important;
        }}

        .ol-sb-status {{
            margin-top: 1rem;
            padding: 0.75rem 0.45rem 0 0.45rem;
            border-top: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            gap: 0.35rem;
            font-size: 0.75rem;
            color: var(--muted);
        }}

        .ol-sb-status-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}

        .ol-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            display: inline-block;
            margin-right: 4px;
        }}

        /* Pill Buttons */
        .stButton > button,
        .stFormSubmitButton > button {{
            min-height: 2.35rem;
            border-radius: 9999px !important;
            border: 1px solid var(--border-strong);
            background: var(--bg);
            color: var(--text);
            font-size: 0.85rem;
            font-weight: 500;
            padding: 0.4rem 1.25rem;
            box-shadow: none !important;
            transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
        }}

        .stButton > button:hover,
        .stFormSubmitButton > button:hover {{
            background: var(--soft);
            border-color: var(--text);
            color: var(--text);
        }}

        .stButton > button:focus-visible,
        .stFormSubmitButton > button:focus-visible {{
            outline: 2px solid var(--text) !important;
            outline-offset: 2px !important;
            box-shadow: none !important;
        }}

        [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"],
        [data-testid="stMainBlockContainer"] .stFormSubmitButton > button[kind="primary"],
        [data-testid="stMainBlockContainer"] .stFormSubmitButton > button[kind="primaryFormSubmit"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primary"],
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primaryFormSubmit"] {{
            background: var(--dark) !important;
            color: var(--dark-text) !important;
            border-color: var(--dark) !important;
            font-weight: 500;
        }}

        [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] p,
        [data-testid="stMainBlockContainer"] .stFormSubmitButton > button[kind="primary"] p,
        [data-testid="stMainBlockContainer"] .stFormSubmitButton > button[kind="primaryFormSubmit"] p,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primary"] p,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primaryFormSubmit"] p {{
            color: var(--dark-text) !important;
        }}

        [data-testid="stMainBlockContainer"] .stButton > button[kind="primary"]:hover,
        [data-testid="stMainBlockContainer"] .stFormSubmitButton > button[kind="primary"]:hover,
        [data-testid="stMainBlockContainer"] .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primary"]:hover,
        [data-testid="stMainBlockContainer"] button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
            background: var(--text) !important;
            border-color: var(--text) !important;
            color: var(--dark-text) !important;
        }}

        .stButton > button:disabled,
        .stFormSubmitButton > button:disabled {{
            background: var(--input) !important;
            border-color: var(--border) !important;
            color: var(--subtle) !important;
            opacity: 1 !important;
            cursor: not-allowed;
        }}

        .stButton > button:disabled p,
        .stFormSubmitButton > button:disabled p {{
            color: var(--subtle) !important;
        }}

        /* Minimal Inputs & Controls */
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea {{
            background-color: var(--input) !important;
            border: 1px solid var(--border) !important;
            color: var(--text) !important;
            border-radius: 10px !important;
            font-size: 0.875rem !important;
            box-shadow: none !important;
        }}

        [data-testid="stTextInput"] input:focus,
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus {{
            background-color: var(--bg) !important;
            border-color: {focus_border} !important;
            box-shadow: none !important;
        }}

        [data-testid="stNumberInput"] button {{
            background-color: var(--input) !important;
            border-color: var(--border) !important;
            color: var(--secondary) !important;
        }}

        [data-testid="stNumberInput"] button:hover {{
            background-color: var(--border) !important;
            color: var(--text) !important;
        }}

        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {{
            background-color: var(--soft) !important;
            border-color: var(--border) !important;
            border-radius: 10px !important;
            font-size: 0.875rem !important;
            color: var(--text) !important;
        }}

        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
        [data-testid="stMultiSelect"] div[data-baseweb="select"] > div:hover {{
            border-color: var(--border-strong) !important;
        }}

        [data-baseweb="tag"] {{
            background-color: var(--input) !important;
            border: 1px solid var(--border) !important;
            border-radius: 9999px !important;
            color: var(--text) !important;
        }}

        [data-testid="stFileUploader"] section {{
            background-color: var(--soft) !important;
            border: 1px dashed var(--border-strong) !important;
            border-radius: 12px !important;
            padding: 1.5rem 1.25rem !important;
        }}

        [data-testid="stFileUploader"] section:hover {{
            border-color: var(--text) !important;
            background-color: var(--bg) !important;
        }}

        /* Forms: light borderless/hairline containment instead of heavy boxes */
        [data-testid="stForm"] {{
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.35rem 1.4rem;
        }}

        [data-testid="stForm"] [data-testid="stVerticalBlock"] {{
            gap: 0.9rem;
        }}

        /* Minimal Expanders */
        [data-testid="stExpander"] {{
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 12px;
            box-shadow: none !important;
        }}

        [data-testid="stExpander"] summary {{
            color: var(--text) !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
        }}

        [data-testid="stCode"] pre {{
            background: var(--soft) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            color: var(--text) !important;
        }}

        [data-testid="stAlert"] {{
            background: var(--soft) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            color: var(--text) !important;
        }}

        /* Text-only Tabs with clean underline */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {{
            gap: 1.25rem;
            border-bottom: 1px solid var(--border);
            margin-bottom: 1.25rem;
        }}

        [data-testid="stTabs"] button[data-baseweb="tab"] {{
            color: var(--muted);
            font-size: 0.88rem;
            font-weight: 450;
            padding: 0.55rem 0.1rem;
            background: transparent !important;
            border: none !important;
        }}

        [data-testid="stTabs"] button[data-baseweb="tab"]:hover {{
            color: var(--text);
            background: transparent !important;
        }}

        [data-testid="stTabs"] button[aria-selected="true"] {{
            color: var(--text) !important;
            font-weight: 550 !important;
        }}

        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            background-color: var(--text) !important;
            height: 2px !important;
        }}

        /* Clean hairlined tables */
        [data-testid="stDataFrame"] {{
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
            background: var(--bg);
        }}

        /* Conversational Chat */
        [data-testid="stChatMessage"] {{
            background: var(--bg);
            border: none;
            border-bottom: 1px solid var(--border);
            border-radius: 0;
            padding: 1.1rem 0.25rem;
            margin-bottom: 0.25rem;
        }}

        [data-testid="stChatMessage"][data-testid*="user"] {{
            background: var(--soft);
        }}

        [data-testid="stChatInput"] > div {{
            background: var(--soft) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 9999px !important;
            padding-left: 0.45rem !important;
            box-shadow: none !important;
        }}

        [data-testid="stChatInput"] > div:focus-within {{
            background: var(--bg) !important;
            border-color: var(--text) !important;
            box-shadow: none !important;
        }}

        /* Custom Minimal Primitives */
        .ol-header {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 1.5rem;
            padding-bottom: 1.1rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid var(--border);
        }}

        .ol-subtitle {{
            color: var(--secondary);
            font-size: 0.94rem;
            font-weight: 400;
            line-height: 1.5;
            margin: 0.3rem 0 0 0;
        }}

        .ol-header-meta {{
            color: var(--muted);
            font-size: 0.8rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            white-space: nowrap;
        }}

        .ol-section-head {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 1rem;
            margin: 1.25rem 0 0.15rem 0;
        }}

        .ol-section-title {{
            color: var(--text);
            font-size: 1.1rem;
            font-weight: 550;
            letter-spacing: -0.015em;
        }}

        .ol-section-caption {{
            color: var(--muted);
            font-size: 0.8rem;
        }}

        /* Borderless typographic metrics inspired by ollama.com */
        .ol-metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 1.5rem;
            padding: 0.75rem 0 1.25rem 0;
        }}

        .ol-metric-val {{
            color: var(--text);
            font-family: "SF Pro Rounded", "SF Pro Display", ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            font-size: 1.65rem;
            font-weight: 550;
            letter-spacing: -0.025em;
            line-height: 1.15;
        }}

        .ol-metric-label {{
            color: var(--muted);
            font-size: 0.8rem;
            margin-top: 0.25rem;
        }}

        /* Single clean hairline list */
        .ol-list {{
            border: 1px solid var(--border);
            border-radius: 12px;
            background: var(--bg);
            overflow: hidden;
        }}

        .ol-list-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.75rem 1.1rem;
            border-bottom: 1px solid var(--border);
            font-size: 0.86rem;
        }}

        .ol-list-row:last-child {{
            border-bottom: none;
        }}

        .ol-list-key {{
            color: var(--secondary);
            white-space: nowrap;
            flex-shrink: 0;
        }}

        .ol-list-val {{
            color: var(--text);
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.81rem;
            text-align: right;
            overflow-wrap: anywhere;
        }}

        .ol-status {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.8rem;
            font-weight: 500;
            color: var(--secondary);
            white-space: nowrap;
        }}

        .ol-note {{
            background: var(--soft);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            font-size: 0.86rem;
            line-height: 1.5;
            color: var(--secondary);
        }}

        .ol-note-success {{
            background: {note_success_bg};
        }}

        .ol-note-warning {{
            background: {note_warning_bg};
        }}

        .ol-note-error {{
            background: {note_error_bg};
            color: var(--text);
        }}

        .ol-empty {{
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 2.25rem 1.5rem;
            text-align: center;
            background: var(--bg);
        }}

        .ol-empty-title {{
            color: var(--text);
            font-size: 0.96rem;
            font-weight: 550;
            margin-bottom: 0.35rem;
        }}

        .ol-empty-body {{
            color: var(--muted);
            font-size: 0.85rem;
            max-width: 480px;
            margin: 0 auto;
            line-height: 1.5;
        }}

        .ol-mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.8rem;
            color: var(--muted);
            overflow-wrap: anywhere;
        }}

        .ol-cite {{
            display: inline-flex;
            align-items: center;
            padding: 0.18rem 0.65rem;
            border-radius: 9999px;
            border: 1px solid var(--border);
            background: var(--soft);
            color: var(--secondary);
            font-size: 0.76rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            white-space: nowrap;
        }}

        @media (max-width: 1180px) {{
            [data-testid="stMainBlockContainer"] {{
                padding: 3.1rem 1.65rem 3.5rem 1.65rem;
            }}
        }}

        @media (max-width: 820px) {{
            .ol-header {{
                flex-direction: column;
                gap: 0.4rem;
            }}
            .ol-metrics {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}

        footer, #MainMenu {{
            visibility: hidden;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
