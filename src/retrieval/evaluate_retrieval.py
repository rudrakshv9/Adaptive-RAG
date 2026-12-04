
"""Compare vector-only and adaptive GraphRAG retrieval."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.retrieval.hybrid import HybridRetriever, _cosine


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "data" / "corpora" / "synthetic_ocr_200"

DEFAULT_BENCHMARK = CORPUS_DIR / "evaluation" / "retrieval_benchmark.json"
DEFAULT_CHUNKS = CORPUS_DIR / "chunks.json"
DEFAULT_INDEX = CORPUS_DIR / "vector_index.json"
DEFAULT_GRAPH = CORPUS_DIR / "knowledge_graph.json"


def load_json(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def calculate_metrics(results, questions, cutoffs):
    metrics = {}
    reciprocal_ranks = []

    for question in questions:
        relevant = set(question["relevant_chunk_ids"])
        ranked_ids = results[question["id"]]

        if not relevant:
            raise ValueError(f"{question['id']} has no relevant chunks.")

        first_rank = next(
            (
                rank
                for rank, chunk_id in enumerate(ranked_ids, start=1)
                if chunk_id in relevant
            ),
            None,
        )

        reciprocal_ranks.append(
            1.0 / first_rank if first_rank is not None else 0.0
        )

    for k in cutoffs:
        recalls = []
        hits = 0

        for question in questions:
            relevant = set(question["relevant_chunk_ids"])
            ranked = results[question["id"]][:k]
            found = len(set(ranked) & relevant)

            recalls.append(found / len(relevant))
            hits += int(found > 0)

        metrics[f"recall@{k}"] = sum(recalls) / len(questions)
        metrics[f"hit_rate@{k}"] = hits / len(questions)

    metrics["mrr@5"] = sum(reciprocal_ranks) / len(questions)
    metrics["questions"] = len(questions)

    return metrics


def run_retrieval_evaluation(
    benchmark_path: Path = DEFAULT_BENCHMARK,
    *,
    chunks_path: Path = DEFAULT_CHUNKS,
    index_path: Path = DEFAULT_INDEX,
    graph_path: Path = DEFAULT_GRAPH,
    top_k: int = 5,
    output_path: Path | None = None,
    write_output: bool = True,
    retriever: HybridRetriever | None = None,
    client=None,
    progress_callback=None,
) -> dict:
    """Compare vector-only and adaptive GraphRAG retrieval on a benchmark set."""
    if top_k < 1:
        raise ValueError("--top-k must be positive.")

    benchmark_path = Path(benchmark_path)
    cutoffs = [k for k in (1, 3, 5) if k <= top_k]
    if top_k not in cutoffs:
        cutoffs.append(top_k)
    cutoffs = sorted(set(cutoffs))

    benchmark = load_json(benchmark_path)
    questions = benchmark["questions"]

    if not questions:
        raise ValueError("Benchmark contains no questions.")

    if retriever is None:
        retriever = HybridRetriever(
            chunks_path=chunks_path,
            index_path=index_path,
            graph_path=graph_path,
            client=client,
        )

    available_ids = set(retriever.entries)

    for question in questions:
        missing = set(question["relevant_chunk_ids"]) - available_ids
        if missing:
            raise ValueError(
                f"{question['id']} references missing chunks: {sorted(missing)}"
            )

    vector_results = {}
    adaptive_results = {}
    routes = Counter()
    graph_only_candidates = Counter()
    graph_added_chunks = {}

    for position, question in enumerate(questions, start=1):
        qid = question["id"]
        query = question["question"]

        # Vector-only baseline.
        query_vector = retriever._query_vector(query)

        vector_hits = []
        for chunk_id, entry in retriever.entries.items():
            score = _cosine(query_vector, entry["embedding"])
            vector_hits.append((chunk_id, score))

        vector_hits.sort(key=lambda item: item[1], reverse=True)

        vector_results[qid] = [
            chunk_id for chunk_id, _ in vector_hits[:top_k]
        ]

        # Adaptive retrieval gets only the same-sized vector candidate pool.
        adaptive = retriever.retrieve(
            query,
            vector_top_k=top_k,
            graph_top_k=5,
            final_top_k=top_k,
        )

        adaptive_results[qid] = [
            chunk["chunk_id"] for chunk in adaptive["chunks"]
        ]

        route = adaptive["routing"]["selected_route"]
        routes[route] += 1

        # Identify graph-retrieved chunks not present in the vector pool.
        added = [
            chunk["chunk_id"]
            for chunk in adaptive["chunks"]
            if "graph" in chunk.get("retrieved_by", [])
            and "vector" not in chunk.get("retrieved_by", [])
        ]

        graph_added_chunks[qid] = added
        graph_only_candidates["total"] += len(added)
        graph_only_candidates["questions_with_additions"] += int(bool(added))

        relevant = set(question["relevant_chunk_ids"])

        vector_hit = bool(set(vector_results[qid]) & relevant)
        adaptive_hit = bool(set(adaptive_results[qid]) & relevant)

        if progress_callback:
            progress_callback(
                position,
                len(questions),
                qid,
                route,
                vector_hit,
                adaptive_hit,
                len(added),
            )

    vector_metrics = calculate_metrics(
        vector_results, questions, cutoffs
    )
    adaptive_metrics = calculate_metrics(
        adaptive_results, questions, cutoffs
    )

    difference = {
        metric: adaptive_metrics[metric] - vector_metrics[metric]
        for metric in vector_metrics
        if metric != "questions"
    }

    report = {
        "benchmark": str(benchmark_path),
        "corpus": benchmark.get("corpus"),
        "configuration": {
            "vector_candidate_limit": top_k,
            "graph_candidate_limit": 5,
            "final_result_limit": top_k,
            "cutoffs": cutoffs,
        },
        "question_count": len(questions),
        "baseline": {
            "name": "vector_only",
            "metrics": vector_metrics,
            "ranked_results": vector_results,
        },
        "adaptive_graphrag": {
            "name": "adaptive_graphrag",
            "metrics": adaptive_metrics,
            "routes": dict(routes),
            "ranked_results": adaptive_results,
            "graph_added_chunks": graph_added_chunks,
            "graph_addition_summary": dict(graph_only_candidates),
        },
        "difference": difference,
    }

    resolved_output = None
    if write_output:
        resolved_output = Path(output_path) if output_path is not None else (
            benchmark_path.parent / "retrieval_evaluation.json"
        )
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        resolved_output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return {
        **report,
        "output_path": str(resolved_output) if resolved_output is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare vector-only and adaptive GraphRAG retrieval."
    )
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive.")

    benchmark = load_json(args.benchmark)
    questions = benchmark.get("questions", [])
    print(f"Evaluating {len(questions)} questions...")
    print(f"Vector candidate limit: {args.top_k}")
    print(f"Graph candidate limit: 5")
    print(f"Final result limit: {args.top_k}")

    def _print_progress(
        position: int,
        total: int,
        qid: str,
        route: str,
        vector_hit: bool,
        adaptive_hit: bool,
        added_count: int,
    ) -> None:
        print(
            f"[{position:02d}/{total:02d}] "
            f"{qid} | route={route:<18} "
            f"vector_hit={str(vector_hit):<5} "
            f"adaptive_hit={adaptive_hit} "
            f"graph_added={added_count}"
        )

    report = run_retrieval_evaluation(
        benchmark_path=args.benchmark,
        chunks_path=args.chunks,
        index_path=args.index,
        graph_path=args.graph,
        top_k=args.top_k,
        output_path=args.output,
        progress_callback=_print_progress,
    )

    vector_metrics = report["baseline"]["metrics"]
    adaptive_metrics = report["adaptive_graphrag"]["metrics"]
    routes = report["adaptive_graphrag"]["routes"]
    graph_only_candidates = report["adaptive_graphrag"]["graph_addition_summary"]
    difference = report["difference"]

    print("\n" + "=" * 65)
    print("RETRIEVAL EVALUATION")
    print("=" * 65)

    for name, metrics in [
        ("Vector-only", vector_metrics),
        ("Adaptive GraphRAG", adaptive_metrics),
    ]:
        print(f"\n{name}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
            else:
                print(f"  {metric}: {value}")

    print("\nAdaptive route distribution:")
    for route, count in sorted(routes.items()):
        print(f"  {route}: {count}")

    print("\nGraph-only additions:")
    print(f"  Total added chunks: {graph_only_candidates['total']}")
    print(
        "  Questions with additions: "
        f"{graph_only_candidates['questions_with_additions']}"
    )

    print("\nDifference (adaptive - vector-only):")
    for metric, value in difference.items():
        print(f"  {metric}: {value:+.4f}")

    print(f"\nReport saved to: {report['output_path']}")


if __name__ == "__main__":
    main()
