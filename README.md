# Adaptive RAG

**Adaptive RAG** (`v0.3.0`) is a local-first, multi-workspace retrieval-augmented generation (RAG) and conversational assistant built with Python, Streamlit, FAISS, NetworkX, PyMuPDF, LangChain Core, and Google Gemini.

It pairs isolated per-corpus PDF ingestion, Gemini-powered knowledge-graph extraction, exact FAISS vector search, and NetworkX graph traversal with a conversational query-intent router that seamlessly switches between direct conversation, document-grounded RAG, and mixed explanations—keeping clean natural-language answers in chat and complete source attribution inside a collapsible **Sources & retrieval inspector**.

---

## Key Capabilities

- **Multi-workspace isolation:** Create and switch between independent corpora under `data/corpora/<workspace_id>/`. Source PDFs, chunks, vector indexes, extraction caches, knowledge graphs, entity corrections, answer caches, and chat threads are isolated per workspace.
- **Clean fresh start:** Fresh GitHub clones start completely empty with automatic directory initialization and a guided onboarding state—no preloaded sample corpus or development dataset is bundled.
- **PDF ingestion & OCR quality diagnostics:** Extracts native PDF text with PyMuPDF (`src/ingestion/corpus.py`), analyzes document structure to exclude bibliography/reference sections from graph extraction, generates chunked passages, records per-page extraction quality (`page_quality_report.json`), and supports optional Tesseract OCR fallback (`--ocr-fallback`).
- **Gemini graph extraction & curation:** Extracts typed entities, aliases, and directed relationships in configurable groups (`1`–`4` chunks/request) with content-hash caching, retry/backoff handling, and UI entity-correction editing before building `knowledge_graph.json` and `knowledge_graph.graphml`.
- **FAISS vector search & NetworkX graph traversal:** Combines normalized cosine similarity via `faiss.IndexFlatIP` with one-hop incoming/outgoing traversal on a `networkx.MultiDiGraph`, adaptive retrieval routing (`vector_first`, `graph_enhanced`, `source_balanced`, `vector_graph_fallback`), and query-aware reranking.
- **Conversational query-intent routing (`src/retrieval/router.py`):** Distinguishes three response modes locally before triggering unnecessary retrieval:
  - **General conversation:** Greetings, chit-chat, and general conceptual questions go directly to Gemini using bounded conversation history with zero vector/graph retrieval and no fabricated sources.
  - **Workspace-grounded RAG:** Corpus-specific and explicit document questions execute full Hybrid RAG with strict citation validation and abstention when evidence is insufficient.
  - **Mixed / contextual follow-ups:** Contextual questions (such as follow-ups asking for simpler explanations or external comparisons) anchor retrieval against the conversation topic, ground workspace facts in document evidence, and allow general model knowledge for plain-language synthesis.
- **Clean presentation & Sources inspector:** Visible chat responses render plain natural language without inline PDF/page/chunk markers, while the collapsible **Sources & retrieval inspector** preserves full source filenames, page numbers, chunk IDs, excerpts, graph relationships, route telemetry, and timings (or explicitly reports `General model response` with no document sources when none were used).
- **Offline awareness & background jobs:** Local operations (ingestion, graph construction, graph visualization, report inspection) work offline; Gemini-dependent actions check internet/API readiness and surface clear status indicators without crashing or exposing raw networking stack traces.

---

## Architecture Overview

```mermaid
flowchart TD
    U["User Message + Recent History"] --> R["Intent Router (src/retrieval/router.py)"]

    R -->|general| G["Direct Gemini Chat (No Retrieval)"]
    R -->|workspace_rag / mixed| H["Hybrid Retriever (src/retrieval/hybrid.py)"]

    subgraph Local_Workspace["Isolated Workspace (data/corpora/&lt;workspace&gt;/)"]
        PDF["source_documents/*.pdf"] --> ING["PyMuPDF Ingestion & Structure Filter"]
        ING --> CHK["chunks.json"]
        CHK --> EXT["Gemini Graph Extraction Cache"]
        EXT --> BLD["NetworkX MultiDiGraph (knowledge_graph.json)"]
        CHK --> IDX["Gemini Embeddings + FAISS Index (vector_index.json)"]
    end

    IDX --> H
    BLD --> H
    H --> RNK["Reranker + Context Compression"]
    RNK --> GEN["Gemini Answer Generation & Citation Check (src/retrieval/answer.py)"]

    G --> UI["Plain Natural-Language Chat + Sources & Retrieval Inspector"]
    GEN --> UI
```

### Pipeline Components

| Component | Module | Purpose |
|---|---|---|
| PDF Ingestion & Quality | [`src/ingestion/corpus.py`](src/ingestion/corpus.py), [`src/ingestion/pdf_loader.py`](src/ingestion/pdf_loader.py), [`src/ingestion/chunker.py`](src/ingestion/chunker.py), [`src/ingestion/document_structure.py`](src/ingestion/document_structure.py) | Extract PDF pages, measure page quality, optionally run Tesseract OCR, split chunks, and separate reference sections for extraction |
| Graph Extraction | [`src/graph/extractor.py`](src/graph/extractor.py) | Extract entities/relationships using Gemini with chunk fingerprinting and incremental caching |
| Graph Builder | [`src/graph/builder.py`](src/graph/builder.py) | Normalize aliases, apply entity corrections, and export `knowledge_graph.json` and `knowledge_graph.graphml` |
| Vector Index | [`src/retrieval/index.py`](src/retrieval/index.py) | Compute and cache normalized Gemini embeddings in `vector_index.json` |
| Hybrid Retrieval | [`src/retrieval/hybrid.py`](src/retrieval/hybrid.py), [`src/retrieval/reranker.py`](src/retrieval/reranker.py) | Adaptive routing (`vector_first`, `graph_enhanced`, `source_balanced`, `vector_graph_fallback`), FAISS scoring, NetworkX traversal, and reranking |
| Conversational Router | [`src/retrieval/router.py`](src/retrieval/router.py) | Framework-agnostic pre-retrieval classification into `general`, `workspace_rag`, and `mixed` with bounded follow-up resolution |
| Answer Generation | [`src/retrieval/answer.py`](src/retrieval/answer.py) | Streaming/non-streaming generation, per-corpus route-isolated answer caching, citation validation, abstention handling, and display formatting |
| Evaluation | [`src/retrieval/evaluate.py`](src/retrieval/evaluate.py), [`src/retrieval/evaluate_retrieval.py`](src/retrieval/evaluate_retrieval.py), [`src/graph/evaluate_extraction.py`](src/graph/evaluate_extraction.py) | Retrieval, RAG answer, and relationship extraction evaluation workflows |
| Streamlit UI | [`src/ui/app.py`](src/ui/app.py), `src/ui/views/`, `src/ui/services/` | Multi-workspace 9-page UI, background job runner, connectivity service, interactive graph explorer, and chat |

---

## Screenshots

### Dashboard
![Dashboard](docs/screenshots/dashboard.png)

### Conversational & Document-Grounded Chat
![Chat](docs/screenshots/chat.png)

### Knowledge Graph Explorer
![Knowledge Graph](docs/screenshots/knowledge_graph.png)

### Evaluation & Report Comparison
![Evaluation](docs/screenshots/evaluation.png)

---

## Technology Stack

- **Language:** Python 3.10+
- **UI Framework:** Streamlit (`>=1.40,<2`)
- **PDF Processing:** PyMuPDF (`PyMuPDF`), optional Tesseract OCR via PyMuPDF when installed locally
- **Embeddings & Generation:** Google Gemini API (`google-genai`)
- **Vector Search:** FAISS CPU (`faiss-cpu`)
- **Knowledge Graph:** NetworkX (`networkx` `MultiDiGraph`)
- **Evidence Abstraction:** LangChain Core `Document` (`langchain-core`)
- **Configuration & CLI Output:** `dotenv`, `rich`
- **Testing:** `pytest`

---

## Prerequisites

- **Python** (3.10 or newer recommended)
- **Google Gemini API key** (required for vector embeddings, graph extraction, chat generation, and live evaluations; local ingestion, graph construction, graph inspection, and viewing saved reports work offline)
- *(Optional)* **Tesseract OCR** installed on `PATH` only if you enable OCR fallback for scanned/image-only PDFs

---

## Installation

### Windows (PowerShell)

```powershell
git clone https://github.com/rudrakshv9/Adaptive-RAG.git
cd Adaptive-RAG

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r req.txt
```

### Linux / macOS (Bash)

```bash
git clone https://github.com/rudrakshv9/Adaptive-RAG.git
cd Adaptive-RAG

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r req.txt
```

---

## Configuration

Copy `.env.example` to `.env` in the repository root and set your Gemini API key:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

`.env` variables (matching [`.env.example`](.env.example)):

```env
GEMINI_API_KEY=your_gemini_api_key_here

# Optional model overrides
# GEMINI_MODEL=gemini-3.5-flash-lite
# GEMINI_EMBEDDING_MODEL=gemini-embedding-001
# GEMINI_EMBEDDING_DIMENSIONS=768
```

You can also configure a browser session API key override and pipeline defaults (`generation_model`, `embedding_model`, `embedding_dimensions`, `default_top_k`, chunking, batch size, request pacing, and cache toggle) inside the **Settings** page in the UI. Session key overrides stay in browser memory only.

---

## Starting the Streamlit Application

```powershell
streamlit run src/ui/app.py
```

Or explicitly via the virtual environment interpreter:

```powershell
.venv\Scripts\python.exe -m streamlit run src/ui/app.py
```

On first launch:
- `data/corpora/` and `data/evaluation/results/` are created automatically if absent.
- No sample documents, prebuilt indexes, or development corpora are bundled—the **Dashboard** opens with a clean empty state prompting you to create your first workspace.
- The left navigation sidebar remains expanded on desktop viewports across page transitions and reruns.

---

## First-Run Workflow (UI)

1. **Create a workspace:** Open **Corpora**, enter a workspace identifier (alphanumeric, dots, underscores, or hyphens, e.g. `propulsion_manuals_v1`), and click **Create Corpus**.
2. **Upload PDFs & run ingestion:** Open **Document Ingestion**, upload one or more PDF files, save them to the workspace, adjust chunk size / overlap or optional OCR settings, and click **Start Ingestion Job** (offline/local).
3. **Run graph extraction:** Open **Graph Extraction** and run **Step 1: Start Graph Extraction** (requires internet + Gemini API key).
4. **Build the knowledge graph:** On the same page, optionally review or add entity corrections and click **Step 2: Build / Rebuild Knowledge Graph** (offline/local). Explore the resulting graph on the **Knowledge Graph** page.
5. **Build the vector index:** Open **Vector Index** and click **Build / Update Vector Index** (requires internet + Gemini API key).
6. **Chat:** Open **Chat**. Ask workspace-grounded questions, conversational questions, or contextual follow-ups. Visible replies appear in plain natural language, while the **Sources & retrieval inspector** under each assistant message displays retrieved document chunks, graph relationships, timings, or `General model response` status.

---

## Multi-Workspace Behavior & Isolation

- Every created workspace lives in its own folder under `data/corpora/<workspace_id>/`:
  - `source_documents/` — uploaded PDFs
  - `chunks.json`, `manifest.json`, `page_quality_report.json` — ingested chunks & page diagnostics
  - `graph_extractions.json`, `graph_extraction_chunks.json`, `entity_corrections.json` — extraction cache & overrides
  - `knowledge_graph.json`, `knowledge_graph.graphml` — built graph outputs
  - `vector_index.json` — FAISS source embeddings
  - `answer_cache.json` — per-corpus answer cache (`general`, `mixed`, and `workspace_rag` keys isolated)
- Chat conversation history and background job locks are scoped per corpus and UI session, preventing cross-workspace leakage.
- All generated files inside `data/corpora/`, `data/processed/`, `data/documents/`, and `data/evaluation/results/` are excluded by [`.gitignore`](.gitignore) so local user data stays private.

---

## CLI Usage

Every backend pipeline module exposes a standalone CLI. Pass `--help` to inspect exact arguments and defaults:

```powershell
python -m src.ingestion.corpus path\to\pdfs --output data\corpora\my_workspace --chunk-size 500 --overlap 100
python -m src.graph.extractor --chunks data\corpora\my_workspace\chunks.json --cache data\corpora\my_workspace\graph_extractions.json --group-size 1
python -m src.graph.builder --extractions data\corpora\my_workspace\graph_extractions.json --chunks data\corpora\my_workspace\chunks.json --output-json data\corpora\my_workspace\knowledge_graph.json --output-graphml data\corpora\my_workspace\knowledge_graph.graphml
python -m src.retrieval.index --chunks data\corpora\my_workspace\chunks.json --output data\corpora\my_workspace\vector_index.json
python -m src.retrieval.query "Your question here" --chunks data\corpora\my_workspace\chunks.json --index data\corpora\my_workspace\vector_index.json --graph data\corpora\my_workspace\knowledge_graph.json --answer
```

Additional CLI modules:
- `python -m src.retrieval.answer "<question>" --context-top-k 8`
- `python -m src.retrieval.hybrid --help`
- `python -m src.graph.evaluate_extraction --help`
- `python -m src.retrieval.evaluate_retrieval --help`
- `python -m src.retrieval.evaluate --help`

---

## Evaluation & Benchmarking

The repository includes reusable evaluation runners and shared question-set definitions under [`data/evaluation/`](data/evaluation/):

- **RAG end-to-end evaluation (`src/retrieval/evaluate.py`):** Evaluates retrieval hit rate, chunk recall, graph relationship recall, citation hit/precision/recall, abstention accuracy, and lexical coverage proxy against a ground-truth evaluation JSON:
  ```powershell
  python -m src.retrieval.evaluate --set data\evaluation\sr71_rag_eval_v2.json --chunks data\corpora\my_workspace\chunks.json --index data\corpora\my_workspace\vector_index.json --graph data\corpora\my_workspace\knowledge_graph.json
  ```
- **Vector-only vs. Adaptive GraphRAG retrieval benchmark (`src/retrieval/evaluate_retrieval.py`):**
  ```powershell
  python -m src.retrieval.evaluate_retrieval --benchmark path\to\retrieval_benchmark.json --chunks data\corpora\my_workspace\chunks.json --index data\corpora\my_workspace\vector_index.json --graph data\corpora\my_workspace\knowledge_graph.json
  ```
- **Graph relationship evaluation (`src/graph/evaluate_extraction.py`):** Evaluates extracted relationships against corpus `gold_relationships.json`.
- You can also run benchmarks and compare saved JSON reports interactively on the **Evaluation** page (`Run Evaluation`, `Inspect Reports`, `Compare Runs`).

> **Note:** Benchmark datasets in `data/evaluation/` define evaluation questions for reference workflows, while source PDFs and generated workspace artifacts are not distributed in public clones. Historical development measurements from internal runs are documented separately in [`PROJECT_LOG.md`](PROJECT_LOG.md) and are specific to those development datasets rather than guarantees across arbitrary corpora.

---

## Running the Test Suite

Run all automated unit, router, pipeline, and Streamlit UI tests (runs offline using isolated temporary directories and mocked model/embedding clients):

```powershell
python -m pytest tests/ -q
```

Verified result: **137 passed**.

---

## Project Directory Structure

```text
Adaptive-RAG/
├── .env.example                    # Environment variable template
├── .gitignore                      # Excludes .env, caches, local PDFs, corpora, graphs, and results
├── .streamlit/
│   └── config.toml                 # Streamlit theme and browser defaults
├── PROJECT_LOG.md                  # Engineering history and historical benchmark records
├── README.md                       # Project documentation
├── req.txt                         # Python dependencies
├── data/
│   └── evaluation/                 # Shared RAG evaluation dataset schemas (no PDFs/corpora bundled)
├── docs/
│   └── screenshots/                # Current v0.3.0 UI screenshots
├── src/
│   ├── graph/
│   │   ├── builder.py              # Knowledge graph normalization & JSON/GraphML export
│   │   ├── evaluate_extraction.py  # Relationship extraction evaluation CLI
│   │   └── extractor.py            # Gemini-powered entity/relationship extraction
│   ├── ingestion/
│   │   ├── chunker.py              # Word-based overlapping chunker
│   │   ├── corpus.py               # Multi-document PDF corpus ingester & quality report CLI
│   │   ├── document_structure.py   # Reference-section filtering for graph extraction
│   │   └── pdf_loader.py           # PyMuPDF text extraction + optional Tesseract OCR fallback
│   ├── retrieval/
│   │   ├── answer.py               # Grounded RAG, general/mixed generation, caching & display cleanup
│   │   ├── evaluate.py             # End-to-end RAG evaluation runner
│   │   ├── evaluate_retrieval.py   # Vector-only vs. adaptive GraphRAG comparison runner
│   │   ├── hybrid.py               # FAISS vector search, NetworkX traversal, adaptive routing
│   │   ├── index.py                # Normalized Gemini embedding index builder
│   │   ├── query.py                # CLI search & cited answer entry point
│   │   ├── reranker.py             # Lexical + graph-aware passage reranker
│   │   └── router.py               # Conversational intent router (general / workspace_rag / mixed)
│   └── ui/
│       ├── app.py                  # Streamlit application entry point
│       ├── config.py               # App version, theme palette tokens, workspace constants
│       ├── graph_canvas.py         # Interactive HTML/canvas subgraph visualizer
│       ├── shell.py                # Permanently expanded desktop navigation sidebar
│       ├── theme.py                # Minimalist monochrome CSS stylesheet
│       ├── ui_kit.py               # Shared typographic cards, metrics, banners, and job drawer
│       ├── services/               # Connectivity checks, corpus manager, job runner, session & settings
│       └── views/                  # All 9 Streamlit pages (Dashboard .. Settings)
└── tests/                          # Automated pytest suite (137 tests)
```

---

## Known Limitations & Future Work

- **Exact in-memory CPU search:** FAISS uses exact CPU `IndexFlatIP` search loaded in memory; approximate nearest-neighbor indexing (e.g., IVF/HNSW) and distributed vector storage are not implemented.
- **Gemini API dependency for semantic stages:** Embedding indexing, graph extraction, chat generation, and live retrieval queries require an active internet connection and valid Gemini API key; local model backends are not yet supported.
- **OCR engine availability:** Scanned/image-only PDFs require a local Tesseract installation on `PATH` when `--ocr-fallback` or UI OCR fallback is enabled; complex table layouts can still produce noisy extractions.
- **Heuristic intent router:** Conversational query routing uses fast, local zero-API heuristics and conversation context rather than an LLM classifier; unusual phrasing may occasionally fall back to general or workspace routes depending on vocabulary overlap.
- **Evaluation proxies:** Automated citation precision and lexical fact coverage in evaluation reports are helpful proxies, not substitutes for manual domain review.
