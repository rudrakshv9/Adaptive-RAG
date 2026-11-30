"""Prepare graph-extraction text while leaving retrieval chunks untouched."""

import re

# Bibliographies in extracted technical PDFs are commonly flattened into the
# preceding paragraph. Require an uppercase heading followed by a numbered
# citation entry, avoiding ordinary prose such as "references to the inlet".
_REFERENCE_HEADING = re.compile(
    r"(?<!\w)(?P<heading>REFERENCES|BIBLIOGRAPHY|WORKS\s+CITED|LITERATURE\s+CITED)"
    r"(?!\w)\s*[:.]?\s+(?=(?:\[\d+\]\s*|\d{1,3}\s*(?:[.)]\s*)?)[A-Z])"
)
_CAPTION_LABEL = re.compile(r"(?i)\bFIGURE\s+\d+[A-Z]?(?:\s*[:.)])?\s*")
_SCAN_ARTIFACT = re.compile(r"\b(?:[A-Z]{1,5}\d{2,}(?:-\d+)+|[A-Z]{1,3}-\d{4,})\b")


def find_reference_heading(text: str) -> int | None:
    """Return the start of a bibliography heading, when followed by entries."""
    for match in _REFERENCE_HEADING.finditer(text):
        return match.start()
    return None


def _remove_caption_artifacts(text: str) -> str:
    # Remove OCR figure labels and scan/plate identifiers while keeping caption
    # wording, which can still carry useful technical evidence.
    text = _CAPTION_LABEL.sub("", text)
    text = _SCAN_ARTIFACT.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def prepare_graph_extraction_chunks(chunks: list[dict]) -> list[dict]:
    """Return extraction copies with bibliography text removed.

    The source chunks are never mutated. Once a references section begins, all
    subsequent chunks from that source are excluded, including chunks where
    the heading itself is no longer present.
    """
    prepared = []
    sources_in_references: set[str] = set()

    for original in chunks:
        source = original.get("source", "")
        if source in sources_in_references:
            continue

        text = original.get("text", "")
        boundary = find_reference_heading(text)
        if boundary is not None:
            sources_in_references.add(source)
            text = text[:boundary]

        text = _remove_caption_artifacts(text)
        if not text:
            continue

        extraction_chunk = dict(original)
        extraction_chunk["text"] = text
        prepared.append(extraction_chunk)

    return prepared
