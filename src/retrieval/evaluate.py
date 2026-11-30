"""Run the SR-71 retrieval and grounded-answer evaluation set."""

import argparse
import json
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .answer import ANSWER_PROMPT_VERSION, answer_question
from .hybrid import GRAPH_PATH, HybridRetriever
from .index import CHUNKS_PATH, INDEX_PATH, PROJECT_ROOT
from .reranker import content_terms

DEFAULT_SET_PATH = PROJECT_ROOT / "data" / "evaluation" / "sr71_rag_eval_v2.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation" / "results"
_ABSTENTION_PATTERNS = [
    re.compile(r"\b(?:does not|doesn't|did not|didn't) (?:provide|specify|state|contain|report|mention|include|give|list)\b", re.I),
    re.compile(r"\bnot (?:provided|specified|stated|available|reported)\b", re.I),
    re.compile(r"\b(?:cannot|can't|could not|couldn't) (?:determine|find|answer)\b", re.I),
    re.compile(r"\binsufficient (?:information|evidence)\b", re.I),
    re.compile(r"\b(?:information|evidence) (?:is|was|appears) insufficient\b", re.I),
    re.compile(r"\b(?:evidence|information|facts?)(?:\s+\w+){0,4}\s+(?:is|are|was|were)\s+insufficient\b", re.I),
    re.compile(r"\binsufficient\b.{0,60}\bto\s+(?:state|provide|determine|find|answer|report)\b", re.I),
    re.compile(
        r"\bno\b.{0,40}\b(?:cost|price|amount|time|value|figure|data|information)\b"
        r".{0,80}\b(?:provided|specified|stated|given|reported|mentioned|available|found|included|listed)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:cost|price|amount|time|value|figure|data|information)\b.{0,80}"
        r"\b(?:is|was|are|were)?\s*(?:not|never|isn't|wasn't)\s*"
        r"(?:provided|specified|stated|given|reported|mentioned|available|found|included|listed)\b",
        re.I,
    ),
    re.compile(
        r"\bno (?:exact )?(?:cost|price|amount|time|value|figure|data|information)\b"
        r".{0,80}\b(?:provided|specified|stated|given|reported|mentioned|available|found)\b",
        re.I,
    ),
    re.compile(r"\bthe document doesn't mention\b", re.I),
]


def _abstained(answer: str) -> bool:
    return any(pattern.search(answer) for pattern in _ABSTENTION_PATTERNS)


def _fact_coverage(expected_facts: list[str], answer: str) -> dict:
    """Approximate fact coverage by content-term overlap; requires human review."""
    answer_terms = content_terms(answer)
    fact_scores = []
    for fact in expected_facts:
        terms = content_terms(fact)
        fact_scores.append(len(terms & answer_terms) / len(terms) if terms else 0.0)
    return {
        "mean": statistics.mean(fact_scores) if fact_scores else None,
        "per_fact": fact_scores,
        "covered_at_0_6": sum(score >= 0.6 for score in fact_scores),
        "total_facts": len(fact_scores),
    }


def _relationship_triples(items: list[dict]) -> set[tuple[str, str, str]]:
    return {
        (
            str(item.get("source", "")).strip().casefold(),
            str(item.get("relation", "")).strip().upper(),
            str(item.get("target", "")).strip().casefold(),
        )
        for item in items
    }


def _run_case(
    case: dict,
    retriever: HybridRetriever,
    client,
    *,
    retrieval_only: bool,
    top_k: int,
) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    retrieval_started = time.perf_counter()
    retrieval = retriever.retrieve(
        case["question"],
        graph_top_k=5,
        final_top_k=top_k,
    )
    retrieval_seconds = time.perf_counter() - retrieval_started

    retrieved_ids = [chunk["chunk_id"] for chunk in retrieval.get("chunks", [])]
    relevant = set(case.get("relevant_chunk_ids", []))
    if relevant:
        matching = relevant & set(retrieved_ids)
        retrieval_hit = bool(matching)
        retrieval_recall = len(matching) / len(relevant)
    else:
        matching = set()
        retrieval_hit = None
        retrieval_recall = None

    expected_relations = _relationship_triples(case.get("expected_graph_relationships", []))
    found_relations = _relationship_triples(retrieval.get("relationships", []))
    if expected_relations:
        graph_hits = expected_relations & found_relations
        graph_recall = len(graph_hits) / len(expected_relations)
    else:
        graph_hits = set()
        graph_recall = None

    record = {
        "case_id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "answerable": case["answerable"],
        "retrieved_chunk_ids": retrieved_ids,
        "relevant_chunk_ids": sorted(relevant),
        "retrieval_hit_at_k": retrieval_hit,
        "relevant_chunk_recall_at_k": retrieval_recall,
        "routing": retrieval.get("routing", {}),
        "expected_graph_relationships": [list(item) for item in sorted(expected_relations)],
        "graph_relationship_recall": graph_recall,
        "retrieval_seconds": retrieval_seconds,
        "started_at": started,
    }

    if retrieval_only:
        return record

    try:
        answer_result = answer_question(
            case["question"],
            client=client,
            retriever=retriever,
            retrieval_result=retrieval,
            context_top_k=8,
            use_cache=False,
        )
    except Exception as error:
        record["answer_error"] = str(error)
        generation_timing = getattr(error, "timings", {})
        record.update(generation_timing)
        if generation_timing.get("generation_seconds") is not None:
            record["total_seconds"] = (
                retrieval_seconds + generation_timing["generation_seconds"]
            )
        return record
    answer = answer_result["answer"]
    citations = answer_result.get("citations", [])
    cited_ids = [citation.get("chunk_id") for citation in citations if citation.get("chunk_id")]
    correct_citations = relevant & set(cited_ids)
    citation_metadata_valid = (
        all(
            citation.get("chunk_id") in retriever.chunk_by_id
            and citation.get("source") == retriever.chunk_by_id[citation["chunk_id"]].get("source")
            and citation.get("page") == retriever.chunk_by_id[citation["chunk_id"]].get("page")
            for citation in citations
        )
        if citations else None
    )
    if case["answerable"]:
        citation_hit = bool(correct_citations)
        citation_precision = len(correct_citations) / len(set(cited_ids)) if cited_ids else 0.0
        citation_recall = len(correct_citations) / len(relevant) if relevant else 0.0
        coverage = _fact_coverage(case.get("expected_facts", []), answer)
        abstention_correct = None
    else:
        citation_hit = None
        citation_precision = None
        citation_recall = None
        coverage = None
        abstention_correct = _abstained(answer)

    record.update({
        "answer": answer,
        "citations": citations,
        "cited_chunk_ids": cited_ids,
        "citation_hit": citation_hit,
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "citation_metadata_valid": citation_metadata_valid,
        "fact_coverage_lexical_proxy": coverage,
        "abstained": _abstained(answer),
        "abstention_correct": abstention_correct,
        **{
            key: value
            for key, value in answer_result.get("timings", {}).items()
            if key != "retrieval_seconds"
        },
        "total_seconds": retrieval_seconds + (answer_result.get("timings", {}).get("generation_seconds") or 0.0),
    })
    return record


def _mean(values: list[float | int | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return statistics.mean(present) if present else None


def _summarize(records: list[dict], retrieval_only: bool, top_k: int) -> dict:
    retrieval_completed = [record for record in records if "retrieval_seconds" in record]
    answer_completed = [record for record in records if "answer" in record]
    successful = [record for record in records if "error" not in record and "answer_error" not in record]
    error_count = sum("error" in record or "answer_error" in record for record in records)
    answerable_cases = [record for record in records if record.get("answerable") is True]
    unanswerable_cases = [record for record in records if record.get("answerable") is False]
    answerable = [record for record in answer_completed if record.get("answerable") is True]
    unanswerable = [record for record in answer_completed if record.get("answerable") is False]
    cross_document_cases = [
        record for record in retrieval_completed
        if record.get("category") == "cross_document"
        and record.get("answerable") is True
        and record.get("relevant_chunk_recall_at_k") is not None
    ]
    retrieval_route_counts = {}
    for record in retrieval_completed:
        route = record.get("routing", {}).get("selected_route")
        if route:
            retrieval_route_counts[route] = retrieval_route_counts.get(route, 0) + 1
    summary = {
        "case_count": len(records),
        "successful_count": len(successful),
        "error_count": error_count,
        "retrieval_completed_count": len(retrieval_completed),
        "answer_completed_count": len(answer_completed),
        "answerable_count": len(answerable_cases),
        "unanswerable_count": len(unanswerable_cases),
        "successful_answerable_count": len(answerable),
        "successful_unanswerable_count": len(unanswerable),
        "retrieval_route_counts": retrieval_route_counts,
        "graph_fallback_count": sum(
            bool(record.get("routing", {}).get("fallback_triggered"))
            for record in retrieval_completed
        ),
        f"retrieval_hit_rate_at_{top_k}": _mean([
            record["retrieval_hit_at_k"] for record in retrieval_completed
            if record.get("answerable") is True
        ]),
        f"mean_relevant_chunk_recall_at_{top_k}": _mean([
            record["relevant_chunk_recall_at_k"] for record in retrieval_completed
            if record.get("answerable") is True
        ]),
        f"mean_cross_document_evidence_recall_at_{top_k}": _mean([
            record["relevant_chunk_recall_at_k"] for record in cross_document_cases
        ]),
        f"cross_document_complete_evidence_rate_at_{top_k}": _mean([
            float(record["relevant_chunk_recall_at_k"] >= 1.0)
            for record in cross_document_cases
        ]),
        "mean_graph_relationship_recall": _mean([record["graph_relationship_recall"] for record in retrieval_completed]),
        "mean_retrieval_seconds": _mean([record["retrieval_seconds"] for record in retrieval_completed]),
    }
    if not retrieval_only:
        timed_answers = [record for record in records if "generation_seconds" in record]
        summary.update({
            "mean_fact_coverage_lexical_proxy": _mean([
                record["fact_coverage_lexical_proxy"]["mean"]
                for record in answerable
                if record.get("fact_coverage_lexical_proxy")
            ]),
            "citation_hit_rate": _mean([record["citation_hit"] for record in answerable]),
            "mean_citation_precision": _mean([record["citation_precision"] for record in answerable]),
            "mean_citation_recall": _mean([record["citation_recall"] for record in answerable]),
            "citation_metadata_accuracy": _mean([
                record.get("citation_metadata_valid")
                for record in answerable
            ]),
            "answerable_abstention_rate": _mean([
                float(record.get("abstained"))
                for record in answerable
                if record.get("abstained") is not None
            ]),
            "answerable_response_rate": _mean([
                float(not record.get("abstained"))
                for record in answerable
                if record.get("abstained") is not None
            ]),
            "abstention_accuracy": _mean([record["abstention_correct"] for record in unanswerable]),
            "mean_generation_seconds": _mean([record.get("generation_seconds") for record in timed_answers]),
            "mean_model_request_seconds": _mean([record.get("model_request_seconds") for record in timed_answers]),
            "mean_request_pacing_seconds": _mean([record.get("request_pacing_seconds") for record in timed_answers]),
            "mean_retry_wait_seconds": _mean([record.get("retry_wait_seconds") for record in timed_answers]),
            "generation_attempts_total": sum(record.get("generation_attempts", 0) for record in timed_answers),
            "semantic_retry_attempts_total": sum(
                record.get("semantic_retry_attempts", 0) for record in timed_answers
            ),
            "answer_cache_hits": sum(record.get("cache_hit", False) for record in answer_completed),
            "mean_context_compression_ratio": _mean([
                record.get("context_compression_ratio") for record in records
                if "context_compression_ratio" in record
            ]),
            "mean_original_context_chars": _mean([
                record.get("original_context_chars") for record in records
                if "original_context_chars" in record
            ]),
            "mean_supplied_context_chars": _mean([
                record.get("supplied_context_chars") for record in records
                if "supplied_context_chars" in record
            ]),
            "mean_total_seconds": _mean([record.get("total_seconds") for record in records]),
        })
    return summary


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate hybrid RAG on a question set and corpus.")
    parser.add_argument("--set", dest="set_path", type=Path, default=DEFAULT_SET_PATH)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH, help="Corpus source chunks JSON")
    parser.add_argument("--index", type=Path, default=INDEX_PATH, help="Corpus vector index JSON")
    parser.add_argument("--graph", type=Path, default=GRAPH_PATH, help="Corpus knowledge graph JSON")
    parser.add_argument("--case", action="append", help="Run only this case ID; repeatable")
    parser.add_argument("--limit", type=int, help="Run only the first N selected cases")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--retrieval-only", action="store_true", help="Skip answer generation")
    parser.add_argument("--output", type=Path, help="Optional explicit JSON results path")
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Reuse completed cases from a compatible prior results JSON and retry the rest",
    )
    args = parser.parse_args()

    evaluation_set = json.loads(args.set_path.read_text(encoding="utf-8"))
    cases = evaluation_set.get("cases", [])
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case["id"] in selected]
        missing = selected - {case["id"] for case in cases}
        if missing:
            parser.error(f"Unknown case ID(s): {', '.join(sorted(missing))}")
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        cases = cases[:args.limit]
    if not cases:
        parser.error("No evaluation cases selected")
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    previous_results = {}
    if args.resume_from:
        if not args.resume_from.is_file():
            parser.error(f"Resume file not found: {args.resume_from}")
        previous = json.loads(args.resume_from.read_text(encoding="utf-8"))
        expected_mode = "retrieval_only" if args.retrieval_only else "full"
        if previous.get("set_id") != evaluation_set.get("set_id"):
            parser.error("Resume file belongs to a different evaluation set")
        if previous.get("mode") != expected_mode:
            parser.error("Resume file uses a different evaluation mode")
        if previous.get("top_k") != args.top_k:
            parser.error("Resume file uses a different --top-k value")
        if not args.retrieval_only and previous.get("answer_prompt_version") != ANSWER_PROMPT_VERSION:
            parser.error("Resume file uses a different answer context/prompt version; start a fresh evaluation")
        previous_results = {
            record.get("case_id"): record
            for record in previous.get("results", [])
            if record.get("case_id")
        }

    from google import genai

    client = genai.Client()
    retriever = HybridRetriever(
        chunks_path=args.chunks,
        index_path=args.index,
        graph_path=args.graph,
        client=client,
    )

    records = []
    for number, case in enumerate(cases, start=1):
        prior = previous_results.get(case["id"])
        same_case_data = (
            prior is not None
            and prior.get("question") == case.get("question")
            and prior.get("answerable") == case.get("answerable")
            and sorted(prior.get("relevant_chunk_ids", []))
            == sorted(case.get("relevant_chunk_ids", []))
        )
        if args.retrieval_only:
            prior_complete = prior is not None and "retrieval_seconds" in prior and "error" not in prior
        else:
            prior_complete = (
                prior is not None
                and "answer" in prior
                and "error" not in prior
                and "answer_error" not in prior
            )
        if same_case_data and prior_complete:
            if not args.retrieval_only and "answer" in prior:
                prior = dict(prior)
                prior["abstained"] = _abstained(prior["answer"])
                if prior.get("answerable") is False:
                    prior["abstention_correct"] = prior["abstained"]
            records.append(prior)
            print(f"[{number}/{len(cases)}] {case['id']}: reusing completed result")
            continue

        print(f"[{number}/{len(cases)}] {case['id']}: {case['question']}")
        try:
            records.append(_run_case(
                case,
                retriever,
                client,
                retrieval_only=args.retrieval_only,
                top_k=args.top_k,
            ))
        except Exception as error:
            records.append({
                "case_id": case["id"],
                "category": case.get("category"),
                "question": case.get("question"),
                "answerable": case.get("answerable"),
                "error": str(error),
            })
            print(f"  ERROR: {error}")

    summary = _summarize(records, args.retrieval_only, args.top_k)
    print("\nEvaluation summary:")
    print(json.dumps(summary, indent=2))

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = args.output or (DEFAULT_RESULTS_DIR / f"{evaluation_set['set_id']}_{timestamp}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({
        "set_id": evaluation_set.get("set_id"),
        "mode": "retrieval_only" if args.retrieval_only else "full",
        "top_k": args.top_k,
        "answer_prompt_version": ANSWER_PROMPT_VERSION,
        "embedding_model": retriever.model,
        "summary": summary,
        "results": records,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDetailed results: {output_path}")


if __name__ == "__main__":
    main()
