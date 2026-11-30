"""Query-aware lexical reranking for hybrid retrieval candidates."""

import re

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
    "does", "for", "from", "how", "in", "is", "it", "of", "on", "or", "that",
    "the", "their", "this", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "with", "component",
}
VECTOR_WEIGHT = 0.60
GRAPH_WEIGHT = 0.20
LEXICAL_WEIGHT = 0.20


def content_terms(text: str) -> set[str]:
    """Normalize text to a small set of content-bearing terms."""
    terms = set()
    for token in re.findall(r"[a-z0-9]+", text.casefold()):
        if token.endswith("s") and len(token) > 4:
            token = token[:-1]
        if token not in _STOP_WORDS and len(token) > 1:
            terms.add(token)
    return terms


def rerank_results(
    query: str,
    results: list[dict],
    *,
    vector_weight: float = VECTOR_WEIGHT,
    graph_weight: float = GRAPH_WEIGHT,
    lexical_weight: float = LEXICAL_WEIGHT,
) -> list[dict]:
    """Blend semantic, graph, and lexical scores, retaining score details."""
    query_terms = content_terms(query)
    reranked = []
    for original in results:
        result = dict(original)
        matched_terms = query_terms & content_terms(result.get("text", ""))
        lexical_score = len(matched_terms) / len(query_terms) if query_terms else 0.0
        vector_score = result.get("vector_rank_score")
        if vector_score is None:
            vector_score = result.get("vector_score")
        vector_score = max(float(vector_score or 0.0), 0.0)
        graph_score = max(float(result.get("graph_score") or 0.0), 0.0)
        final_score = (
            vector_weight * vector_score
            + graph_weight * graph_score
            + lexical_weight * lexical_score
        )
        result["lexical_score"] = lexical_score
        result["matched_terms"] = sorted(matched_terms)
        result["score"] = final_score
        reranked.append(result)
    reranked.sort(key=lambda item: item["score"], reverse=True)
    return reranked
