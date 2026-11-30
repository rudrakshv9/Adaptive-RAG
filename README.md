# Adaptive RAG

Adaptive RAG is a local retrieval-augmented generation system that combines vector search with knowledge-graph evidence to retrieve relevant information from technical PDF documents.

It uses query-dependent retrieval routing, hybrid retrieval, and reranking to improve evidence selection. For answer generation, it uses Google Gemini to produce concise, source-cited responses with support for abstaining when sufficient evidence is unavailable.

## Key Features

- **PDF ingestion:** Extracts text from PDFs, processes document structure, and splits content into searchable chunks.
- **Vector retrieval:** Generates embeddings and retrieves semantically relevant document passages.
- **Knowledge graph extraction:** Extracts entities and relationships from document chunks, with validation and entity correction support.
- **Adaptive retrieval:** Selects between vector-first and graph-enhanced retrieval based on the query.
- **Hybrid retrieval and reranking:** Combines retrieval signals and reranks candidate passages.
- **Source-grounded generation:** Uses Gemini to generate answers with citations, context compression, and abstention.
- **Evaluation:** Provides retrieval and answer-evaluation workflows for measuring system performance.

## Architecture

The system follows this workflow:

1. **Ingestion:** PDFs are parsed, quality-checked, and divided into chunks.
2. **Indexing:** Chunks are converted into vector embeddings and stored in a searchable index.
3. **Graph extraction:** Relevant chunks are processed to identify entities and relationships, which are assembled into a knowledge graph.
4. **Adaptive retrieval:** Incoming queries are routed through the appropriate retrieval strategy. Vector and graph evidence can be combined.
5. **Reranking:** Retrieved passages are scored and reordered according to query relevance.
6. **Generation:** Relevant evidence is passed to Gemini, which generates a cited response or abstains when evidence is insufficient.

The retrieval and graph-processing components run locally. Gemini API access is used for embedding generation, graph extraction, and answer generation.

## Retrieval Evaluation

The primary retrieval benchmark uses five technical PDFs and 25 manually labelled questions. It compares vector-only retrieval against the adaptive retrieval strategy.

**Corpus:** `data/corpora/multi_domain_200_ocr/`

**Benchmark:** `data/corpora/multi_domain_200_ocr/evaluation/retrieval_benchmark.json`

### Results

| Metric | Vector-only | Adaptive RAG |
|---|---:|---:|
| Recall@1 | 60.33% | 59.67% |
| HitRate@1 | 72.00% | 72.00% |
| Recall@3 | 87.67% | **91.00%** |
| HitRate@3 | 100.00% | 100.00% |
| Recall@5 | 92.67% | 92.00% |
| HitRate@5 | 100.00% | 100.00% |
| MRR@5 | 84.67% | 84.67% |

Adaptive retrieval improved Recall@3 by **3.33 percentage points** compared with vector-only retrieval. HitRate@3 and MRR@5 remained unchanged, while Recall@1 and Recall@5 were marginally lower.

The adaptive router selected vector-first retrieval for 21 questions and graph-enhanced retrieval for 4. Graph retrieval contributed additional relevant evidence across 3 questions.

These results are specific to a relatively small, manually labelled benchmark. They do not establish that graph-enhanced retrieval universally outperforms vector search.

The complete machine-readable results, including per-question rankings and routing information, are available in:

`data/corpora/multi_domain_200_ocr/evaluation/retrieval_evaluation.json`

## Technology Stack

- **Language:** Python
- **PDF processing:** PyMuPDF
- **Embeddings and generation:** Google Gemini API
- **Retrieval:** Vector search, hybrid retrieval, custom reranking
- **Knowledge graph:** Custom entity and relationship extraction and graph construction
- **Interface:** Streamlit
- **Testing:** pytest

## Installation and Usage

### Requirements

- Python
- A Google Gemini API key
- Dependencies listed in `req.txt`

### Setup

Clone the repository and create a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r req.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=your_preferred_model
```

`GEMINI_MODEL` is optional if the application already has a default model configured.

### Run the chat interface

The current Streamlit interface uses the existing indexed SR-71 corpus under `data/processed/`. The required processed files must be available before launching it.

```powershell
streamlit run src/ui/app.py
```

The interface streams generated responses, displays source chunks, and reports retrieval and generation timings. It currently operates on the configured indexed corpus; document upload and interactive corpus selection are not implemented.

### Pipeline commands

The individual pipeline stages can be run independently:

| Stage | Command |
|---|---|
| PDF ingestion | `python -m src.ingestion.corpus --help` |
| Vector indexing | `python -m src.retrieval.index --help` |
| Graph extraction | `python -m src.graph.extractor --help` |
| Graph construction | `python -m src.graph.builder --help` |
| Retrieval evaluation | `python -m src.retrieval.evaluate_retrieval --help` |

Run each command with `--help` to see its available arguments and configure input and output paths for your corpus.

## Testing

Run the automated test suite:

```powershell
python -m pytest tests/test_hybrid.py tests/test_answer.py tests/test_corpus_ingestion.py tests/test_document_structure.py tests/test_extractor_batch.py tests/test_graph_builder.py tests/test_pdf_loader.py -q
```

The manual ingestion and extraction scripts are not included in this command because they may modify generated data or make API requests.

## Limitations

- The retrieval benchmark contains 25 manually labelled questions and is not representative of every document domain.
- Retrieval quality depends on document extraction quality, chunking, and graph extraction.
- Gemini API access is required for embedding generation, graph extraction, and answer generation.
- The current chat interface uses a configured indexed corpus rather than supporting arbitrary PDF uploads.
- Citation metrics and lexical fact-coverage measurements are evaluation proxies, not substitutes for comprehensive human assessment.

## Project Structure

```text
src/
├── graph/
│   ├── builder.py
│   ├── evaluate_extraction.py
│   └── extractor.py
├── ingestion/
│   ├── chunker.py
│   ├── corpus.py
│   ├── document_structure.py
│   └── pdf_loader.py
├── retrieval/
│   ├── answer.py
│   ├── evaluate.py
│   ├── evaluate_retrieval.py
│   ├── hybrid.py
│   ├── index.py
│   ├── query.py
│   └── reranker.py
└── ui/
    └── app.py

tests/
```

For implementation decisions, experiment history, detailed evaluation results, and development notes, see [`PROJECT_LOG.md`](PROJECT_LOG.md).
