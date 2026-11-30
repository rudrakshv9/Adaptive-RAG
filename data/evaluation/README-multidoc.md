# Multi-document evaluation set

The SR-71 evaluation set remains the single-document regression benchmark. The current multi-document set is `multidoc_rag_eval_v1.json`; it covers five new PDFs with two answerable checks and one intended abstention per document, plus a cross-document comparison.

Each case should include:

- `id`, `document_id`, `category`, and a natural-language `question`;
- `answerable` and manually reviewed `expected_facts`;
- `relevant_chunk_ids` for every chunk that contains evidence needed to answer;
- optional `expected_graph_relationships` for graph-specific questions.

The current set has 16 cases: 11 answerable and 5 unanswerable, including one cross-document comparison. Across future versions, continue covering different topics, PDF lengths, section structures, and tables where they appear. Record page-level scan/layout issues in the corpus manifest and do not score questions whose evidence could not be extracted.

Build gold chunk IDs from the generated `chunks.json`; do not handwrite IDs. Review source passages and answerability before running the evaluator. Start with retrieval-only mode; generation evaluation can be run separately when API use is intended.
