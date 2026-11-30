def chunk_documents(
    pages: list[dict],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """
    Split extracted page text into overlapping word-based chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    chunks = []

    for page in pages:
        words = page["text"].split()

        start = 0

        while start < len(words):
            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            document_id = page.get("document_id")
            chunk_id = f"{page['source']}_p{page['page']}_c{len(chunks)}"
            if document_id:
                chunk_id = f"{document_id}_p{page['page']}_c{len(chunks)}"

            chunk = {
                "chunk_id": chunk_id,
                "source": page["source"],
                "page": page["page"],
                "text": chunk_text,
            }
            if document_id:
                chunk["document_id"] = document_id
            chunks.append(chunk)

            if end == len(words):
                break

            start = end - overlap

    return chunks
