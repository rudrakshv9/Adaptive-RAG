"""Vector and graph retrieval utilities with lazy public exports."""

__all__ = ["HybridRetriever", "build_vector_index"]

def __getattr__(name):
    if name == "HybridRetriever":
        from .hybrid import HybridRetriever
        return HybridRetriever
    if name == "build_vector_index":
        from .index import build_vector_index
        return build_vector_index
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
