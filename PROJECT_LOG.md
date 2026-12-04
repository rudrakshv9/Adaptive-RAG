# Adaptive RAG project log

This file records problems, changes, measured results, and resume-ready outcomes. Keep measurements tied to the evaluation-set version and results file that produced them. Do not present lexical coverage as a human-judged correctness score. Include a project-completion walkthrough for the user covering architecture, design decisions, technologies, evaluation methodology/results, limitations, and likely interview questions.

## Current project snapshot

- Corpus: SR-71 technical document, indexed as original chunks for vector retrieval and graph extraction.
- Evaluation set: `data/evaluation/sr71_rag_eval_v2.json` (12 questions: 10 answerable, 2 intended abstentions).
- Latest complete result: `data/evaluation/results/sr71_rag_eval_v2_20261127T121301Z.json` (answer prompt version 2, with context compression).
- Latest full-set metrics: 12/12 cases completed; retrieval hit@8 1.00; relevant-chunk recall@8 1.00; graph relationship recall 1.00; citation hit rate 1.00; citation precision 0.95; citation recall 0.975; citation metadata accuracy 1.00; abstention accuracy 1.00; lexical fact-coverage proxy 0.886.
- Latest full-set context size: average 22,310 original characters reduced to 9,545 supplied characters (56.3%). Average retrieval 0.43 s; generation wall 3.82 s, including 2.73 s pacing and 0 retry-wait seconds; measured model request 1.08 s. This run used one generation attempt per case.

## Problems, solutions, and measured impact

### Reference text contaminating graph extraction

- **Problem:** Bibliographies and reference text could be treated as graph evidence, including chunks that mixed body text and references.
- **Solution:** Added document-structure preprocessing to remove only reference portions from graph-extraction text while retaining original chunks for vector retrieval. The logic uses section structure rather than SR-71 identifiers.
- **Impact:** Original retrieval chunks remain available; references are excluded from graph extraction. No separate before/after quality score was recorded.

### Unmatched graph relationship for oxidizer

- **Problem:** Graph construction reported four unmatched relationships.
- **Solution:** Skipped the first, second, and fourth unmatched edges as directed; added the missing `oxidizer` node for the third.
- **Impact:** The graph built with the dataset-specific correction. Later retrieval evaluation reported graph relationship recall of 1.00 on the v2 set.

### Fuel-savings evidence missed by retrieval

- **Problem:** `SR-71.pdf_p14_c20`, which states the nearly 6,000 lbm result, was absent from the vector candidate pool when only five candidates were considered. Raising final top-k alone did not help because the candidate pool stayed capped at five.
- **Solution:** Increased the default vector candidate pool to 12, allowing the reranker to consider more passages.
- **Impact:** `sr71-08` moved from a miss at top 8 and top 12 to a hit at top 8. The complete v2 retrieval evaluation then reached 10/10 answerable questions at top 8 (1.00 recall).

### Answer context omitted lower-ranked evidence

- **Problem:** The answer generator initially received only two chunks, while useful passages appeared at ranks 5 and 7.
- **Solution:** Raised answer context to the retrieved top 8. Clarified the fuel-savings question's comparator and corrected the engine-life answer's gold source to `SR-71.pdf_p6_c6` in evaluation set v2.
- **Impact:** The fuel-savings answer returned nearly 6,000 lbm with the correct source; the engine-life answer identified Pratt & Whitney and the 50-hour limit. The current v2 run reached 1.00 citation hit rate across answerable cases.

### Citation validation rejected valid abstentions

- **Problem:** The prompt allowed an uncited abstention, but answer validation rejected it when retrieval had returned passages. Some valid abstention wording was also not recognized by the evaluator.
- **Solution:** Allowed explicit abstentions without citations, broadened abstention wording detection, and recalculated saved abstention results during resume.
- **Impact:** Both unanswerable cases completed and were scored correctly in the final v2 summary (abstention accuracy 1.00).

### Gemini 503s interrupted full evaluations

- **Problem:** High-demand 503 responses left full evaluations incomplete; rerunning all cases repeated successful generation requests.
- **Solution:** Added four-attempt exponential backoff, a 4.5-second request-start interval, and `--resume-from` support that reuses completed cases and retries unfinished ones.
- **Impact:** The v2 evaluation reached 12/12 completed cases with zero errors. Resume reused completed answers rather than regenerating them.

### Answer citation display and repeated-query latency

- **Problem:** Citation IDs returned separately by Gemini could be omitted from displayed answer text; repeated identical questions paid generation cost again; aggregate generation timing mixed API time with pacing and retry delays.
- **Solution:** Added an inline-citation fallback, streamed answer text in the CLI, added a persistent answer cache at `data/processed/answer_cache.json`, and split timing into model-request, pacing, retry-wait, and generation-wall fields.
- **Impact (manual check, 2026-11-27):** The first inlet-shock query streamed successfully: retrieval 0.60 s and generation wall/model request 1.04 s, with one attempt and no pacing or retry wait. Repeating the same query produced a cache hit: retrieval 0.58 s and generation 0.00 s. This single sample saved about 1.06 s end-to-end (roughly 65%); retrieval and query embedding still ran. The evaluator bypasses the answer cache so benchmark runs continue to measure generation. Streaming showed `[C1]`/`[C2]` markers; the CLI source list now labels each source with its citation ID.

### Long answer context on new queries

- **Problem:** The answer prompt included all text from up to eight retrieved chunks. The full evaluation's 11.72 s mean generation wall time included retry and pacing delays, so it did not establish how much prompt size contributed.
- **Solution:** Keep the top two chunks intact and reduce lower-ranked chunks to up to four query-matched sentences with nearby context. Citation labels still identify the original source chunks. Added supplied/original context character counts and a compression ratio to answer timings; incremented the answer prompt version so prior answer-cache entries are not reused for the changed prompt.
- **Impact (full v2 run, 2026-11-27):** All 12 cases completed with no errors. Retrieval and graph recall remained 1.00; citation hit, metadata accuracy, and abstention accuracy were 1.00. Citation precision was 0.95 and recall 0.975. Mean supplied context was 56.3% smaller. Model-request time averaged 1.08 s, with no retries; generation wall time averaged 3.82 s including 2.73 s of pacing. These figures establish a compressed-context baseline; a before/after latency claim needs comparable measurements that separate model request, pacing, and retry time.

## Resume-ready bullets (draft)

- Built a hybrid vector and knowledge-graph RAG system for a technical aircraft document; reached 100% expected-evidence recall at top 8 and 100% graph-relation recall on a 12-question evaluation set.
- Added cited answer generation and explicit abstention handling; the v2 evaluation completed all 12 cases with 100% citation hit rate, 100% citation metadata accuracy, and 2/2 correct abstentions.
- Reduced average supplied context by 56.3% with query-aware sentence selection while retaining a 100% citation hit rate across the 12-case v2 evaluation.
- Improved candidate retrieval by widening the vector pool from 5 to 12, recovering a previously missed fuel-performance passage and raising answerable evidence recall from 90% to 100% at top 8.
- Added resumable evaluation with bounded retries to recover from intermittent Gemini 503 responses without regenerating completed cases.

Keep the 0.886 lexical coverage proxy labeled as approximate if it is mentioned. The cache-latency improvement above is from one repeated query and should be measured over a larger sample before using it as a rÃ©sumÃ© claim.

### Local demo UI

- **Problem:** The retrieval and cited-answer pipeline was only convenient to demonstrate from the command line, making it harder to show as an interactive project.
- **Solution:** Added a local Streamlit chat page that reuses the existing retrieval/answer functions, streams answer text, lists source chunks, and reports generation/cache timing. Added launch instructions and the Streamlit dependency.
- **Impact:** A browser-based demonstration is now available once the dependency is installed. No new evaluation or latency result has been recorded for the UI; it uses the existing v2 pipeline, and no model call was made while implementing it.

### Multi-document ingestion and first retrieval baseline

- **Problem:** The working prototype read one PDF into shared `data/processed` files; same-named documents could collide, and the evaluator always opened the SR-71 chunks, index, and graph.
- **Solution:** Added a corpus ingester that accepts a PDF file or directory tree, assigns stable path-based document IDs, writes a manifest and chunks to a separate corpus directory, and leaves legacy single-document chunk IDs unchanged. Added corpus-specific paths to vector indexing, graph extraction/building, and evaluation. Added guidance and a reviewed evaluation set with manually verified evidence labels.
- **Impact:** The isolated corpus contains 6 PDFs and 276 original retrieval chunks. The corrected 16-case retrieval-only baseline completed with no evaluation errors: top-8 hit rate 100% (11/11 answerable cases), mean relevant-chunk recall 95.5%, and mean retrieval time 0.53 seconds. Five AH-64 pages and one SR-71 page have no extractable text and remain OCR/layout-fallback candidates.

### Grouped synchronous graph extraction and embedding quota handling

- **Problem:** Per-chunk graph extraction made too many sequential Gemini calls for a multi-PDF corpus. Increasing group size alone caused duplicate chunk IDs and truncated JSON in some table-heavy chunks. Building the vector index with the original 32-text batch also hit the observed free-tier embedding token-per-minute quota.
- **Solution:** Added synchronous grouped extraction for up to four independent chunks per request, with exact chunk-ID validation, per-chunk cache writes, unchanged 4.5-second pacing and retries, plus recursive splitting of malformed groups down to singleton extraction. Added focused offline tests for response attribution, invalid IDs, grouping, and fallback. Vector indexing now accepts batch-size and request-interval settings, defaults to 16 chunks and 30 seconds, honors API retry-after delays, and checkpoints each completed batch.
- **Measured impact:** The first grouped pass processed 262/274 graph chunks (95.6%) in 5m49s. Splitting malformed groups and retrying only the 12 failures recovered 6 more chunks, raising coverage to 268/274 (97.8%), a +2.2 percentage-point gain over the first pass; six table-heavy chunks remain malformed even as singleton calls. The vector index completed all 276 retrieval chunks, reusing 32 vectors from the first successful batch and pacing the rest after the quota response. Manual review found valid retrieved support omitted from the initial gold labels: AH-64 pages 5 and 102 support the FLYRT and blade-element module answer; Kursk page 7 supports the Barents Sea location and 116-meter depth. After correcting labels and rerunning only affected cases, retrieval hit rate is 100% (11/11), mean relevant-chunk recall 95.5%, and mean retrieval time 0.53s. The original results remain preserved. Focused extractor tests pass (5/5).
- **Interpretation:** These are the first measured multi-PDF results, not a before/after quality comparison; no earlier multi-PDF baseline exists. The extraction coverage gain measures recovery from malformed grouped responses, while retrieval scores establish where to focus the next iteration.
- **Answer-evaluation baseline:** The first 16-case generation run completed without API errors. Five of five intended unanswerable cases abstained correctly; citation metadata accuracy was 100%, citation hit rate 90.9%, precision 81.8%, and recall 90.9%. Mean lexical fact-coverage proxy was 76.8% (approximate, not a human correctness score). The cross-document case exposed a reproducible failure: retrieval returned Su-57 evidence but omitted B-2 evidence, so the answer safely abstained despite the answer being in the corpus.

### Adaptive source balance for comparison questions

- **Problem:** A comparative question naming two PDFs retrieved only one documentâs evidence. The answer prompt then abstained because it lacked the B-2 side of the comparison. Simply increasing the global top-k could add noise without guaranteeing both sides.
- **Solution:** Detect comparison-style questions. When a query names multiple source documents, reserve query-relevant candidates from each named document using generic filename matching; when it does not name multiple sources, balance the strongest document matches. Keep one query-relevant passage per source intact through answer-context compression. The answer prompt now asks for evidence from each document before comparing, with a clear abstention format. Ordinary factual retrieval retains its existing ranking path.
- **Evaluation expansion:** Added `data/evaluation/multidoc_rag_eval_v2.json` with three new reviewed questions: a B-2/Su-57 rewording without document names, AH-64 versus helicopter power sources, and Kursk versus helicopter power sources. The set now has 19 cases total (14 answerable, 5 intended abstentions, and 4 cross-document questions across three source pairs). Corrected one B-2 evidence label to the retrieved passage that explicitly names the A320 benchmark.
- **Measured impact (19-case answer evaluation):** Saved at `data/evaluation/results/multidoc_rag_answer_eval_v4_sourcebalanced.json`. The run completed 19/19 cases with no errors. Top-8 retrieval hit rate, mean relevant-chunk recall, mean cross-document evidence recall, and complete evidence rate for cross-document cases were all 100%. All four cross-document questions retrieved every required evidence chunk and received cited answers. Citation hit rate and recall were 100%, precision was 82.7%, metadata accuracy was 100%, and all 5/5 intended abstentions were correct. Mean lexical fact-coverage proxy was 81.5% (approximate, not a human correctness score). Mean generation wall time was 3.53s (1.17s model request and 2.36s pacing). The new questions exercise three document pairs and one unnamed-source query, but 19 cases are still a small prototype evaluation rather than evidence of performance on arbitrary PDFs.
- **Historical v4 result:** The v4 run reported all four comparison questions answered, but a later full generation run showed that `cross-01` can inconsistently abstain despite complete retrieved evidence. This is a generation reliability issue, not a retrieval miss.


### Multi-document answer consistency follow-up

- **Problem:** The v4 run looked stronger than a fresh full run: on v5, `cross-01` retrieved complete evidence from both documents but the model abstained. A single successful answer was not enough to establish stable multi-document generation.
- **Change:** Added `answerable_abstention_rate` and `answerable_response_rate` to evaluation summaries so correct abstentions on unanswerable cases do not conceal false abstentions on answerable ones. Recomputed the summary from the saved v5 answers; all 19 records were reused and no Gemini requests were made.
- **Latest measured impact:** `data/evaluation/results/multidoc_rag_answer_eval_v6_sourcebalanced.json` contains 19/19 completed cases (14 answerable, 5 intended abstentions), zero errors, 100% top-8 evidence recall, and complete evidence for all 4/4 cross-document questions. Five of five intended abstentions were correct. One of 14 answerable questions was incorrectly abstained on, yielding a 92.9% answerable response rate. Citation hit rate/recall were 92.9%, precision 77.4%, and citation metadata accuracy 100%. Mean lexical coverage proxy was 77.7% (approximate only). The full evaluation had mean generation wall time 3.57s, including 2.42s of request pacing and 1.15s model-request time. These results show a retrieval success and an answer consistency gap; the 19-question set is still too small to claim broad PDF reliability.
- **Next step:** Manually inspect the saved answers and their citations for factual support and unnecessary citations, then run a small repeatability check on `cross-01` with the same evidence to quantify whether the false abstention is intermittent. Only after that should we decide whether to add a bounded retry/fallback for answerable comparisons or prioritize the observed OCR/text-extraction gaps. Avoid more full-set runs unless a material change is made.


### Manual answer/citation audit and cross-document repeatability

- **Audit scope:** Reviewed the 14 answerable saved responses in `multidoc_rag_answer_eval_v6_sourcebalanced.json` against their cited passages in `data/corpora/text_pdfs/chunks.json`. The factual content in the 13 generated answers was generally supported by the corpus passages. `cross-01` was the exception: it abstained despite complete B-2 and Su-57 evidence being present in retrieval context.
- **Citation findings:** Several answers cite more chunks than needed (`ah64-01`, `b2-01`, `kursk-01`); in `cross-03`, the AH-64 front-matter citation is weak support for the blade-element module claim, while the conclusion passage is relevant. Some extra citations in `cross-02` contain specific supporting detail absent from the evaluation's gold chunk list. Therefore exact chunk-ID citation precision is a conservative benchmark proxy and can undercount semantically valid supporting passages; it still usefully flags overcitation and weak citations for human review.
- **Repeatability check:** Ran `cross-01` three additional times with answer-cache bypass and separate result files `cross01_repeat_1.json` through `cross01_repeat_3.json`. Retrieval returned complete evidence every time (100% evidence recall on all 3). The generator answered with citations once and incorrectly abstained twice (2/3 false abstentions). One run also experienced a Gemini 503 and succeeded after the configured retry. This confirms the answer failure is variable generation behavior, not missing retrieval evidence.
- **Next action:** The conditional comparison retry is now implemented and has passed focused live and controlled checks (see the follow-up section below). The next useful work is a citation-focused cleanup and review of evaluation gold labels; do not start OCR/layout work for `cross-01`, since its evidence is extractable and retrieved.


### Conditional retry for source-balanced comparisons

- **Problem:** On the prior uncached check, `cross-01` retrieved all required evidence but the model falsely abstained in 2/3 generations.
- **Solution:** Added a source-specific comparison reminder to the initial prompt only when retrieval preserves passages from at least two source documents. If that response explicitly abstains, generation gets one semantic retry. The retry is accepted only when the final answer has inline evidence labels from both required sources; otherwise the original abstention is kept. Comparison responses are buffered so a rejected first attempt is not streamed to the user. Added retry timing counts to evaluation output. Ordinary single-document questions retain their previous request path.
- **Focused results:** Three fresh uncached `cross-01` evaluations after the change all returned cited answers with complete retrieval evidence; the initial response succeeded in one model attempt each, so the semantic fallback did not trigger in these live runs. A mocked response check exercised the fallback: it accepted a retry citing both sources, rejected one citing only one source, and streamed only the final response. `kursk-03` and `power-03` each still abstained correctly with one generation attempt and zero semantic retries. The per-run outputs are saved as `cross01_semantic_retry_1.json` through `_3.json`, plus `semantic_retry_unanswerable_kursk.json` and `semantic_retry_unanswerable_power.json`.
- **Interpretation / next step:** The focused sample improved from 1/3 cited answers in the preceding repeatability check to 3/3 after adding source-specific instructions. This is a small, model-variable sample and does not establish broad improvement. The fallback branch is verified with controlled responses but did not trigger in the live checks. Keep this targeted behavior and include cross-document answer consistency in the next full regression after other meaningful changes; do not rerun the full set solely to generate a new headline score.


### Full regression after comparison-answer change

- **Evaluation:** Ran the complete `multidoc_rag_eval_v2` set once after adding the source-specific comparison reminder and guarded retry. Saved at `data/evaluation/results/multidoc_rag_answer_eval_v7_semantic_retry.json`.
- **Measured impact:** 19/19 completed with zero errors. Retrieval hit@8, mean relevant-chunk recall@8, cross-document evidence recall, and complete evidence for cross-document cases were all 100%. All 14/14 answerable cases produced an answer (answerable false-abstention rate 0% in this run); all 5/5 intended unanswerable cases abstained correctly. Citation hit rate/recall and citation metadata accuracy were 100%; exact gold-chunk precision was 81.5%. Mean lexical fact-coverage proxy was 83.5% (approximate only). Mean generation wall time was 3.76s, consisting of 1.05s model-request time and 2.71s request pacing. No semantic retry was needed across the 19 cases, so this result mainly measures the new source-specific first-pass instruction and overall full-set behavior.
- **Interpretation / next step:** This is a strong single-run regression result after the earlier 2/3 false-abstention sample, but output variability remains possible; avoid claiming a stable 100% answer rate from one run. The next project milestone is page-level extraction-quality reporting and OCR/layout fallback for the already observed pages with no extractable text, followed by targeted checks of table-heavy graph-extraction failures. The full evaluation should be rerun after that material ingestion change, not repeatedly without code changes. A vector database remains unnecessary at the current corpus size.


### Page-level extraction quality report and OCR/layout fallback

- **Observed issue:** The six-PDF corpus manifest only counted pages with any extracted text, so it did not distinguish truly blank pages from pages with a small, unusable text fragment. Direct page inspection found 5 textless AH-64 pages, 1 AH-64 page with just 10 characters/two words, and 1 textless SR-71 page; all seven contain an embedded page image.
- **Implementation:** `extract_pdf_pages` now records per-page native/final character and word counts, image/drawing counts, a simple quality status, extraction method, and OCR status. Sparse native text first gets a sorted-block layout pass. Optional Tesseract OCR is limited to sparse/suspect pages and replaces native text only when it improves the quality score. The existing `load_pdf` return shape and nonempty-page behavior remain unchanged. Corpus ingestion writes `page_quality_report.json`; `--quality-report-only` refreshes that report without touching chunks, the manifest, vector indexes, or extraction caches. OCR ingestion into an existing chunks directory is rejected; use a new output directory to avoid stale indexes/caches.
- **Measured report:** The report at `data/corpora/text_pdfs/page_quality_report.json` covers all 235 pages: 228 passed the character/word heuristic, 1 was low-text, and 6 had no native text. Seven pages need OCR review. Tesseract is not installed/on PATH in this environment, so OCR was correctly marked unavailable and no OCR text was inserted. The existing 276 chunks, manifest, vector index, and graph extraction cache were left untouched.
- **Next action:** Install/configure Tesseract, rerun the report-only command with `--ocr-fallback`, then visually inspect OCR output on those seven pages. If recovered text is good, ingest into a new corpus directory and run targeted retrieval checks before rebuilding its index/graph. OCR/layout treatment for the six table-heavy graph-extraction failures remains a separate follow-up; those pages have native text and fail at graph extraction rather than page detection.


### Rule-based adaptive retrieval routing

- **Problem:** Retrieval always executed the same vector/graph combination. Comparison source balancing existed, but direct fact lookups and relationship questions had no explicit route distinction or traceable route decision.
- **Solution:** Added local, rule-based route classification: direct lookups use vector-first retrieval; relationship, role, control, and component queries enable graph evidence and graph-weighted reranking; multi-document comparisons retain source-balanced candidates. The comparison detector now requires two named sources or an explicit plural-document cue, avoiding routing a one-document phrase such as "comparison benchmark" as a multi-document question. Vector-first queries broaden to graph evidence if none of their top three vector candidates shares a content term with the query. Results and evaluation records include route, fallback, graph-candidate, and reranking telemetry. No LLM classifier call was added.
- **Multi-document retrieval measurement:** `data/evaluation/results/multidoc_rag_eval_v3_adaptive_routing.json` completed 19/19 cases with no errors. Top-8 hit rate, relevant-chunk recall, cross-document evidence recall, and complete evidence rate remained 100%. Routes: 15 vector-first, 4 source-balanced, 0 graph fallbacks. Mean retrieval 0.50s. This required 19 Gemini query-embedding requests and made no answer-generation requests.
- **Graph-route measurement:** `data/evaluation/results/sr71_adaptive_route_smoke.json` exercised three SR-71 relationship questions. All three selected graph-enhanced routing, with top-8 relevant-chunk recall 100%, graph-relation recall 100%, and mean retrieval 0.57s. Three additional query-embedding requests; no answer generation.
- **Limitations / next step:** The heuristic fallback did not trigger on either set, so it is implemented but not empirically exercised on a real miss. The 19-case set also contains no graph-relationship gold cases; the focused SR-71 subset provides only three. Keep routes visible, gather a small set of route-specific failures, and run a full answer evaluation once after the routing design settles. The classifier is intentionally transparent and may need more query forms as corpus domains broaden.

## OCR-to-chunking integration validation

### Synthetic scanned PDF benchmark

Validated the OCR pipeline using `synthetic_hydraulic_manual_scanned.pdf`, a five-page image-only synthetic technical manual.

OCR recognition results:
- Pages processed: 5
- Pages where OCR was used: 5
- Normalized reference characters: 8,310
- Normalized recognized characters: 8,229
- Character Error Rate (CER): 1.32%
- Word Error Rate (WER): 3.27%

These results apply only to this clean, digitally generated synthetic benchmark. They are not representative of general real-world OCR accuracy.

### OCR-to-corpus ingestion verification

Ran full corpus ingestion with OCR enabled and verified the generated chunks and manifest.

Results:
- Corpus: `synthetic_ocr_test`
- Documents: 1
- PDF pages: 5
- Native pages without text: 5
- Pages where OCR was used: 5
- Pages with extracted text: 5
- Pages without extracted text: 0
- Extracted text recorded in manifest: 8,225 characters
- Generated chunks: 5
- Chunk distribution: one chunk per page
- Chunk metadata: `chunk_id`, `page`, and `source` populated
- Expected technical terms found across chunks: hydraulic, accumulator, actuator, contamination, pressure

The manifest's document and chunk counts agree with the generated corpus output. Page-level content previews confirm that OCR-extracted headings and technical paragraphs reach the chunking stage.

### Current conclusion

OCR text successfully flows through PDF extraction, corpus ingestion, chunk generation, and manifest creation for the synthetic scanned-PDF benchmark.

Downstream vector indexing, graph extraction, and retrieval using this OCR-derived corpus have not yet been validated.


### Multi-domain adaptive retrieval evaluation

- **Evaluation corpus:** Five technical PDFs, 356 chunks, and 25 manually labelled retrieval questions.
- **Comparison:** Vector-only cosine-similarity retrieval against adaptive GraphRAG retrieval, using a top-5 result limit.
- **Results:** Vector-only Recall@1/3/5 was 60.33%/87.67%/92.67%; adaptive retrieval achieved 59.67%/91.00%/92.00%. Both achieved 72% HitRate@1, 100% HitRate@3 and HitRate@5, and 84.67% MRR@5.
- **Graph contribution:** Four questions selected graph-enhanced routing; graph retrieval added four chunks across three questions. The other 21 questions used vector-first routing.
- **Interpretation:** Adaptive retrieval improved Recall@3 by 3.33 percentage points without changing hit rates or MRR. Recall@1 and Recall@5 were marginally lower. This is a modest result on a small manually labelled benchmark, not evidence of universal GraphRAG superiority.
- **Reproducibility:** The evaluation is implemented in `src/retrieval/evaluate_retrieval.py`. Development corpus artifacts remain local only (excluded from public Git releases via `.gitignore`).
- **Validation:** The safe automated test suite passed: 55 tests.



## v0.2.0  FAISS, NetworkX, and LangChain Core integration

- **FAISS integration:** Replaced the production Python cosine-scoring loop with an exact, in-memory `faiss.IndexFlatIP` index. Corpus and query embeddings are normalized so inner-product scores represent cosine similarity. Existing cached embeddings are reused; no additional embedding API calls are required.
- **NetworkX integration:** Added `MultiDiGraph` reconstruction in the hybrid retriever and adjacency-based traversal of incoming and outgoing edges. Directed relationships, parallel edges, evidence metadata, and deterministic edge ordering are preserved.
- **LangChain Core integration:** Represented selected answer evidence using `langchain_core.documents.Document`, with source, page, chunk ID, and citation-label metadata. Gemini generation continues to use the existing Google GenAI client.
- **Vector-scoring benchmark:** On 356 chunks with 768-dimensional embeddings, measured over 300 alternating iterations after 20 warm-up iterations, median Python cosine scoring took 34.1452 ms and FAISS scoring took 0.2202 ms. This is a 155.06x speedup (approximately 99.35% lower median scoring time). This is a local scoring microbenchmark, not an end-to-end RAG latency measurement; it excludes API calls, graph traversal, reranking, and generation.
- **Retrieval-quality regression:** Re-ran the five-PDF, 25-question benchmark. Results remained unchanged from the v0.1.0 baseline: Recall@1/3/5 was 59.67%/91.00%/92.00%, HitRate@1/3/5 was 72%/100%/100%, and MRR@5 was 84.67%. The existing 3.33-percentage-point Recall@3 advantage over vector-only retrieval was preserved. No broader retrieval-quality improvement is claimed.
- **Automated validation:** Added FAISS-versus-cosine equivalence and zero-vector tests, plus NetworkX traversal regression coverage for incoming, outgoing, parallel, between-seed, and unrelated edges. Full test suite: **58 passed**.
- **Dependencies:** Added `faiss-cpu`, `networkx`, and `langchain-core` to `req.txt`. `pip check` reported no broken requirements.
- **Limitations:** FAISS currently uses exact CPU search and an in-memory index. The speed result measures vector scoring only. Retrieval quality is evaluated on a small manually labelled benchmark and remains unchanged from the previous release.


## v0.3.0 — Multi-workspace UI, conversational routing, and public distribution

- **Multi-workspace Streamlit application (`src/ui/`):** Replaced the legacy single-corpus prototype UI with a 9-page local-first interface (`Dashboard`, `Document Ingestion`, `Vector Index`, `Graph Extraction`, `Knowledge Graph`, `Chat`, `Evaluation`, `Corpora`, `Settings`), persistent desktop navigation sidebar, background job queue, interactive entity-neighborhood explorer, and connectivity diagnostics.
- **Conversational intent router (`src/retrieval/router.py`):** Added local pre-retrieval classification into `general`, `workspace_rag`, and `mixed` modes with bounded conversation-context resolution, separate route-isolated answer caching, and plain-language answer formatting backed by the **Sources & retrieval inspector**.
- **Clean public GitHub distribution:** Untracked development corpus/evaluation files from Git (`data/corpora/`), added `.env.example`, bootstrapped empty data directories cleanly on first run without loading development datasets, and verified empty-state startup + multi-workspace pipeline behavior in an isolated fresh-clone environment.
- **Automated validation:** Complete offline pytest suite: **137 passed** (unit, extraction/builder, FAISS/NetworkX hybrid retrieval, router/chatbot, connectivity, corpus/evaluation services, and Streamlit `AppTest` UI coverage).
