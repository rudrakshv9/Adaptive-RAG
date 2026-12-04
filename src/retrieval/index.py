"""Build and maintain a cached Gemini embedding index for source chunks."""

import hashlib
import json
import math
import os
import re
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.json"
INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "vector_index.json"
DEFAULT_MODEL = "gemini-embedding-001"
DEFAULT_DIMENSIONS = 768
DEFAULT_BATCH_SIZE = 16
DEFAULT_REQUEST_INTERVAL_SECONDS = 30.0


def _fingerprint(chunk: dict, model: str, dimensions: int) -> str:
    payload = {
        "chunk_id": chunk["chunk_id"],
        "source": chunk["source"],
        "page": chunk["page"],
        "text": chunk["text"],
        "model": model,
        "dimensions": dimensions,
        "task_type": "RETRIEVAL_DOCUMENT",
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Chunks file not found: {path}")
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list):
        raise ValueError("chunks.json must contain a JSON list.")
    required = {"chunk_id", "source", "page", "text"}
    ids = set()
    for chunk in chunks:
        if not isinstance(chunk, dict) or not required.issubset(chunk):
            raise ValueError("Every source chunk must include chunk_id, source, page, and text.")
        if chunk["chunk_id"] in ids:
            raise ValueError(f"Duplicate chunk ID: {chunk['chunk_id']}")
        if not isinstance(chunk["text"], str) or not chunk["text"].strip():
            raise ValueError(f"Chunk has no text: {chunk['chunk_id']}")
        ids.add(chunk["chunk_id"])
    return chunks


def _load_existing_index(path: Path) -> dict:
    if not path.exists():
        return {"format_version": 1, "model": None, "dimensions": None, "entries": {}}
    index = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(index, dict) or not isinstance(index.get("entries"), dict):
        raise ValueError(f"Invalid vector index structure: {path}")
    return index


def _write_index(index: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(index, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def embed_texts(
    texts: list[str],
    *,
    model: str,
    dimensions: int,
    task_type: str,
    client=None,
) -> list[list[float]]:
    """Call Gemini embeddings lazily; importing this module makes no API call."""
    if not texts:
        return []
    if client is None:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types

        load_dotenv()
        client = genai.Client()
    else:
        from google.genai import types

    response = client.models.embed_content(
        model=model,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=dimensions,
        ),
    )
    embeddings = getattr(response, "embeddings", None) or []
    if len(embeddings) != len(texts):
        raise ValueError("Embedding response count does not match the input count.")

    vectors = []
    for embedding in embeddings:
        values = getattr(embedding, "values", None)
        if values is None or len(values) != dimensions:
            raise ValueError(f"Expected an embedding with {dimensions} dimensions.")
        vector = [float(value) for value in values]
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding contains a non-finite value.")
        vectors.append(vector)
    return vectors


def build_vector_index(
    chunks_path: Path = CHUNKS_PATH,
    index_path: Path = INDEX_PATH,
    model: str = DEFAULT_MODEL,
    dimensions: int = DEFAULT_DIMENSIONS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    request_interval_seconds: float = DEFAULT_REQUEST_INTERVAL_SECONDS,
    client=None,
    progress_callback=None,
    cancel_event=None,
) -> dict:
    """Embed original retrieval chunks and checkpoint reusable vectors."""
    if dimensions < 1 or batch_size < 1 or request_interval_seconds < 0:
        raise ValueError("dimensions and batch_size must be positive; request interval cannot be negative.")

    chunks = _load_chunks(Path(chunks_path))
    existing = _load_existing_index(Path(index_path))
    same_configuration = (
        existing.get("format_version") == 1
        and existing.get("model") == model
        and existing.get("dimensions") == dimensions
    )
    previous = existing["entries"] if same_configuration else {}
    entries = {}
    pending = []

    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        fingerprint = _fingerprint(chunk, model, dimensions)
        cached = previous.get(chunk_id)
        vector = cached.get("embedding") if isinstance(cached, dict) else None
        if (
            cached
            and cached.get("fingerprint") == fingerprint
            and isinstance(vector, list)
            and len(vector) == dimensions
        ):
            entries[chunk_id] = cached
        else:
            pending.append((chunk, fingerprint))

    index = {
        "format_version": 1,
        "model": model,
        "dimensions": dimensions,
        "entries": entries,
    }

    last_request_at = None
    embedded_count = 0
    for start in range(0, len(pending), batch_size):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Vector indexing cancelled.")
        batch = pending[start:start + batch_size]
        for attempt in range(1, 5):
            if last_request_at is not None:
                elapsed = time.monotonic() - last_request_at
                time.sleep(max(0.0, request_interval_seconds - elapsed))
            last_request_at = time.monotonic()
            try:
                vectors = embed_texts(
                    [chunk["text"] for chunk, _ in batch],
                    model=model,
                    dimensions=dimensions,
                    task_type="RETRIEVAL_DOCUMENT",
                    client=client,
                )
                break
            except Exception as error:
                code = getattr(error, "code", None)
                message = str(error)
                is_retryable = code == 429 or code in {500, 502, 503, 504}
                if not is_retryable or attempt == 4:
                    raise
                retry_values = re.findall(r"retry in\s+([0-9]+(?:\.[0-9]+)?)\s*s", message, re.IGNORECASE)
                retry_values += re.findall(r"retryDelay['\"]?\s*:\s*['\"]([0-9]+(?:\.[0-9]+)?)s", message, re.IGNORECASE)
                retry_after = max((float(value) for value in retry_values), default=5.0 * attempt)
                delay = max(request_interval_seconds, retry_after)
                print(f"Embedding API error ({code}); retrying in {delay:.0f}s (attempt {attempt + 1}/4).")
                time.sleep(delay)
                last_request_at = time.monotonic() - request_interval_seconds
        for (chunk, fingerprint), vector in zip(batch, vectors):
            chunk_id = chunk["chunk_id"]
            index["entries"][chunk_id] = {
                "source": chunk["source"],
                "page": chunk["page"],
                "fingerprint": fingerprint,
                "embedding": vector,
            }
        _write_index(index, Path(index_path))
        embedded_count += len(batch)
        if progress_callback:
            progress_callback(embedded_count, len(pending))

    # Also write an empty/fully-reused index and prune entries for removed chunks.
    if not pending or len(index["entries"]) != len(chunks):
        _write_index(index, Path(index_path))
        embedded_count += len(batch)
        if progress_callback:
            progress_callback(embedded_count, len(pending))

    return {
        "total_chunks": len(chunks),
        "embedded": len(pending),
        "reused": len(chunks) - len(pending),
        "model": model,
        "dimensions": dimensions,
        "index_path": str(index_path),
    }


def main() -> None:
    import argparse
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description="Build or update the vector index for a chunk file.")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--output", type=Path, default=INDEX_PATH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--request-interval", type=float, default=DEFAULT_REQUEST_INTERVAL_SECONDS)
    args = parser.parse_args()

    load_dotenv()
    model = os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_MODEL)
    dimensions = int(os.getenv("GEMINI_EMBEDDING_DIMENSIONS", str(DEFAULT_DIMENSIONS)))
    summary = build_vector_index(
        chunks_path=args.chunks,
        index_path=args.output,
        model=model,
        dimensions=dimensions,
        batch_size=args.batch_size,
        request_interval_seconds=args.request_interval,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
