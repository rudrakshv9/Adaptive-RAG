# Adaptive RAG

Adaptive RAG is a local retrieval-augmented generation system that combines vector search with knowledge-graph evidence to retrieve relevant information from technical PDF documents.

It uses query-dependent retrieval routing, hybrid retrieval, and reranking to improve evidence selection. For answer generation, it uses Google Gemini to produce concise, source-cited responses with support for abstaining when sufficient evidence is unavailable.

## Key Features

- **PDF ingestion:** Extracts text from PDFs, processes document structure, and splits content into searchable chunks.
- **Vector retrieval:** Uses FAISS CPU for exact similarity search over normalized document embeddings.
- **Knowledge graph extraction:** Extracts entities and relationships from document chunks, with validation and entity correction support.
- **Graph processing:** Uses NetworkX directed multigraphs to preserve incoming, outgoing, and parallel relationships.
- **Adaptive retrieval:** Selects between vector-first and graph-enhanced retrieval based on the query.
- **Hybrid retrieval and reranking:** Combines vector and graph evidence with custom reranking.
- **Source-grounded generation:** Uses Gemini to generate answers with citations, context compression, and abstention.
- **Standardized evidence:** Uses LangChain Core `Document` objects to represent retrieved evidence and metadata.
- **Evaluation:** Provides retrieval and answer-evaluation workflows for measuring system performance.

## Architecture

The system follows this workflow:

1. **Ingestion:** PDFs are parsed, quality-checked, and divided into chunks.
2. **Indexing:** Chunks are converted into vector embeddings. FAISS CPU builds an exact similarity-search index using normalized embeddings.
3. **Graph extraction:** Relevant chunks are processed to identify entities and relationships, which are assembled into a NetworkX directed multigraph.
4. **Adaptive retrieval:** Incoming queries are routed through the appropriate retrieval strategy. Vector and graph evidence can be combined.
5. **Graph traversal:** NetworkX is used to traverse incoming and outgoing relationships around relevant seed entities while preserving parallel edges.
6. **Reranking:** Retrieved passages are scored and reordered according to query relevance.
7. **Generation:** Retrieved evidence is represented using LangChain Core `Document` objects and passed to Gemini, which generates a cited response or abstains when evidence is insufficient.

The retrieval and graph-processing components run locally. Gemini API access is used for embedding generation, graph extraction, and answer generation. FAISS indexing and similarity search run on the CPU.

## Retrieval Evaluation

The primary retrieval benchmark uses five technical PDFs and 25 manually labelled questions. It compares vector-only retrieval against the adaptive retrieval strategy.

**Corpus:** `data/corpora/multi_domain_200_ocr/`

**Benchmark:** `data/corpora/multi_domain_200_ocr/evaluation/retrieval_benchmark.json`

### Retrieval Quality Results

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

These retrieval-quality results are unchanged from the v0.1.0 baseline. The v0.2.0 changes therefore preserve the existing retrieval behaviour while introducing a faster FAISS-backed vector-scoring implementation and additional graph-processing capabilities.

These results are specific to a relatively small, manually labelled benchmark. They do not establish that graph-enhanced retrieval universally outperforms vector search.

The complete machine-readable results, including per-question rankings and routing information, are available in:

`data/corpora/multi_domain_200_ocr/evaluation/retrieval_evaluation.json`

### FAISS Vector-Scoring Benchmark

A separate microbenchmark compares the original Python cosine-similarity implementation against FAISS CPU using the same query and corpus embeddings.

**Benchmark configuration:**

- Corpus size: 356 chunks
- Embedding dimensions: 768
- Warm-up iterations: 20 per implementation
- Measured iterations: 300, alternating between implementations
- Measurement: Median scoring time using `time.perf_counter()`

| Metric | Python Cosine Similarity | FAISS CPU |
|---|---:|---:|
| Median scoring time | 34.1452 ms | **0.2202 ms** |

**Measured speedup: 155.06×**

FAISS achieved approximately **99.35% lower median vector-scoring time** than the Python reference implementation in this local benchmark.

This is a vector-scoring microbenchmark, not an end-to-end RAG latency comparison. It excludes embedding API calls, graph traversal, reranking, and answer generation. Results are specific to the tested hardware, corpus, and benchmark configuration.

## Technology Stack

- **Language:** Python
- **PDF processing:** PyMuPDF
- **Embeddings and generation:** Google Gemini API (`google-genai`)
- **Vector search:** FAISS CPU, NumPy
- **Knowledge graph:** NetworkX, custom entity and relationship extraction
- **Evidence representation:** LangChain Core `Document`
- **Retrieval:** Adaptive routing, hybrid retrieval, custom reranking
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
git clone https://github.com/rudrakshv9/Adaptive-RAG.git
cd Adaptive-RAG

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

### Pipeline Commands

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

Run the complete automated test suite:

```powershell
python -m pytest tests/ -q
```

**Latest test result:** 58 passed.

The test suite covers retrieval, FAISS scoring, graph traversal, answer generation, PDF ingestion, document structure, graph extraction, and graph construction.

## Limitations

- The retrieval benchmark contains 25 manually labelled questions and is not representative of every document domain.
- Retrieval quality depends on document extraction quality, chunking, and graph extraction.
- The FAISS performance benchmark measures vector scoring only and does not represent end-to-end query latency.
- The current FAISS implementation uses an exact CPU index; approximate nearest-neighbour indexing and GPU acceleration are not implemented.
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
