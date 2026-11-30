
"""Command-line hybrid retrieval and grounded answer generation."""

import argparse
import json
import os

from pathlib import Path
from dotenv import load_dotenv

from .hybrid import GRAPH_PATH, HybridRetriever
from .index import CHUNKS_PATH, DEFAULT_DIMENSIONS, DEFAULT_MODEL, INDEX_PATH


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Search chunks and graph evidence, or generate a cited answer."
    )
    parser.add_argument(
        "query",
        help="Natural-language question or search query",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Maximum evidence chunks to return",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=CHUNKS_PATH,
        help="Path to the corpus chunks JSON",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=INDEX_PATH,
        help="Path to the vector index JSON",
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=GRAPH_PATH,
        help="Path to the knowledge graph JSON",
    )
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Generate a source-grounded answer instead of retrieval JSON",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force fresh answer generation (only applies with --answer)",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    model = os.getenv(
        "GEMINI_EMBEDDING_MODEL",
        DEFAULT_MODEL,
    )
    dimensions = int(
        os.getenv(
            "GEMINI_EMBEDDING_DIMENSIONS",
            str(DEFAULT_DIMENSIONS),
        )
    )

    retriever = HybridRetriever(
        chunks_path=args.chunks,
        index_path=args.index,
        graph_path=args.graph,
        model=model,
        dimensions=dimensions,
    )

    result = retriever.retrieve(
        args.query,
        final_top_k=args.top_k,
    )

    if not args.answer:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    from .answer import answer_question

    answer_result = answer_question(
        args.query,
        context_top_k=args.top_k,
        retriever=retriever,
        retrieval_result=result,
        use_cache=not args.no_cache,
    )

    print("\nAnswer")
    print("=" * 80)
    print(answer_result["answer"])

    if answer_result["citations"]:
        print("\nSources")
        print("=" * 80)

        for citation in answer_result["citations"]:
            print(
                f"- {citation['source']}, page {citation['page']} "
                f"({citation['chunk_id']})"
            )

    timings = answer_result["timings"]

    print("\nPerformance")
    print("=" * 80)
    print(f"Retrieval:          {timings.get('retrieval_seconds', 0.0):.2f}s")
    print(f"Generation:         {timings.get('generation_seconds', 0.0):.2f}s")
    print(f"Model request:      {timings.get('model_request_seconds', 0.0):.2f}s")
    print(f"Retry wait:         {timings.get('retry_wait_seconds', 0.0):.2f}s")
    print(f"Generation attempts:{timings.get('generation_attempts', 0):>3}")
    print(f"Cache hit:          {timings.get('cache_hit', False)}")
    print(f"Context chunks:     {timings.get('context_chunk_count', 0)}")
    print(
        f"Context compression:{timings.get('context_compression_ratio', 0.0):>7.1%}"
    )


if __name__ == "__main__":
    main()
