
"""Ingest a directory of PDFs into an isolated, multi-document corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from .chunker import chunk_documents
from .pdf_loader import (
    MIN_TEXT_CHARACTERS,
    MIN_TEXT_WORDS,
    extract_pdf_pages,
    is_tesseract_available,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "corpora" / "text_pdfs"


def _document_id(relative_path: Path) -> str:
    """Make a stable, readable ID that distinguishes same-named files."""
    normalized = relative_path.as_posix().casefold()
    slug = re.sub(r"[^a-z0-9]+", "-", relative_path.stem.casefold()).strip("-") or "document"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{digest}"


def discover_pdfs(input_path: Path) -> list[Path]:
    """Return PDFs in deterministic order from one file or a directory tree."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"PDF input path not found: {input_path}")
    if input_path.is_file():
        if input_path.suffix.casefold() != ".pdf":
            raise ValueError("Input file must have a .pdf extension.")
        return [input_path]
    if not input_path.is_dir():
        raise ValueError("PDF input must be a PDF file or a directory.")
    pdfs = sorted(
        (
            path for path in input_path.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".pdf"
        ),
        key=lambda path: path.relative_to(input_path).as_posix().casefold(),
    )
    if not pdfs:
        raise ValueError(f"No PDF files found under: {input_path}")
    return pdfs


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def ingest_corpus(
    input_path: Path,
    output_dir: Path,
    *,
    chunk_size: int = 500,
    overlap: int = 100,
    ocr_fallback: bool = False,
    quality_report_only: bool = False,
    ocr_dpi: int = 300,
    progress_callback=None,
) -> dict:
    """Extract PDFs, report page quality, and optionally apply OCR fallback.

    Quality-only runs write a separate report and leave existing corpus files
    untouched. OCR ingestion into a corpus with existing chunks is rejected so
    existing vector and extraction caches cannot silently become stale.
    """
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()

    if input_path.is_dir() and (
        output_dir == input_path or input_path in output_dir.parents
    ):
        raise ValueError("Output directory cannot be inside the PDF input directory.")

    if (
        ocr_fallback
        and not quality_report_only
        and (output_dir / "chunks.json").exists()
    ):
        raise ValueError(
            "OCR fallback ingestion must use a new output directory to preserve "
            "the existing corpus and its vector/extraction caches."
        )

    pdf_paths = discover_pdfs(input_path)

    if input_path.is_file():
        relative_paths = {pdf_paths[0]: Path(pdf_paths[0].name)}
    else:
        relative_paths = {
            path: path.relative_to(input_path)
            for path in pdf_paths
        }

    all_chunks = []
    document_records = []
    quality_documents = []

    for index, pdf_path in enumerate(pdf_paths, start=1):
        relative_path = relative_paths[pdf_path]
        document_id = _document_id(relative_path)

        page_records = extract_pdf_pages(
            pdf_path,
            ocr_fallback=ocr_fallback,
            ocr_dpi=ocr_dpi,
        )
        pdf_page_count = len(page_records)

        # Relative source labels remain unambiguous when folders contain files
        # with the same basename. The default single-document pipeline is unchanged.
        source = relative_path.as_posix()

        for page in page_records:
            page["source"] = source
            page["document_id"] = document_id

        text_pages = [
            page for page in page_records if page["text"]
        ]
        chunks = chunk_documents(text_pages, chunk_size, overlap)
        all_chunks.extend(chunks)

        quality_pages = [
            {
                key: value
                for key, value in page.items()
                if key not in {"text", "document_id"}
            }
            for page in page_records
        ]

        quality_documents.append({
            "document_id": document_id,
            "source": source,
            "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            "page_count": pdf_page_count,
            "pages": quality_pages,
        })

        document_records.append({
            "document_id": document_id,
            "source": source,
            "relative_path": relative_path.as_posix(),
            "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            "pdf_page_count": pdf_page_count,
            "pages_with_text": len(text_pages),
            "pages_without_extracted_text": pdf_page_count - len(text_pages),
            "native_pages_without_text": sum(
                page["native_text_chars"] == 0 for page in page_records
            ),
            "pages_needing_ocr": sum(
                page["needs_ocr"] for page in page_records
            ),
            "ocr_pages_used": sum(
                page["ocr_status"] == "used" for page in page_records
            ),
            "extracted_text_chars": sum(
                len(page["text"]) for page in text_pages
            ),
            "chunk_count": len(chunks),
        })

        if progress_callback:
            progress_callback(index, len(pdf_paths), source)

    all_quality_pages = [
        page
        for document in quality_documents
        for page in document["pages"]
    ]

    quality_report = {
        "format_version": 1,
        "report_type": "page_extraction_quality",
        "input_name": input_path.name,
        "document_count": len(quality_documents),
        "page_count": len(all_quality_pages),
        "ocr_fallback_enabled": ocr_fallback,
        "ocr_engine_available": (
            is_tesseract_available() if ocr_fallback else None
        ),
        "quality_thresholds": {
            "minimum_text_characters": MIN_TEXT_CHARACTERS,
            "minimum_text_words": MIN_TEXT_WORDS,
        },
        "summary": {
            "ok_pages": sum(
                page["quality"] == "ok" for page in all_quality_pages
            ),
            "low_text_pages": sum(
                page["quality"] == "low_text" for page in all_quality_pages
            ),
            "no_text_pages": sum(
                page["quality"] == "no_text" for page in all_quality_pages
            ),
            "suspect_text_pages": sum(
                page["quality"] == "suspect_text" for page in all_quality_pages
            ),
            "pages_needing_ocr": sum(
                page["needs_ocr"] for page in all_quality_pages
            ),
            "ocr_pages_used": sum(
                page["ocr_status"] == "used" for page in all_quality_pages
            ),
            "ocr_engine_unavailable_pages": sum(
                page["ocr_status"] == "engine_unavailable"
                for page in all_quality_pages
            ),
        },
        "documents": quality_documents,
    }

    quality_report_path = output_dir / "page_quality_report.json"
    _atomic_json(quality_report_path, quality_report)

    if quality_report_only:
        return {
            "report_type": quality_report["report_type"],
            "document_count": quality_report["document_count"],
            "page_count": quality_report["page_count"],
            "summary": quality_report["summary"],
            "quality_report_path": str(quality_report_path),
        }

    manifest = {
        "format_version": 1,
        "corpus_id": output_dir.name,
        "input_name": input_path.name,
        "chunk_size_words": chunk_size,
        "overlap_words": overlap,
        "document_count": len(document_records),
        "chunk_count": len(all_chunks),
        "page_quality_report": quality_report_path.name,
        "documents": document_records,
    }

    # Write only to the requested corpus directory. These files are separate
    # from data/processed, which remains the SR-71 baseline.
    _atomic_json(output_dir / "chunks.json", all_chunks)
    _atomic_json(output_dir / "manifest.json", manifest)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDFs into a separate multi-document corpus."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="A PDF file or directory containing PDFs",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument(
        "--ocr-fallback",
        action="store_true",
        help="Use PyMuPDF's Tesseract OCR on low-text pages (requires Tesseract)",
    )
    parser.add_argument(
        "--quality-report-only",
        action="store_true",
        help="Write page_quality_report.json without changing chunks or manifest",
    )
    parser.add_argument("--ocr-dpi", type=int, default=300)

    args = parser.parse_args()

    manifest = ingest_corpus(
        args.input,
        args.output,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        ocr_fallback=args.ocr_fallback,
        quality_report_only=args.quality_report_only,
        ocr_dpi=args.ocr_dpi,
    )

    if args.quality_report_only:
        print(json.dumps(manifest, indent=2))
    else:
        print(json.dumps({
            "corpus_id": manifest["corpus_id"],
            "documents": manifest["document_count"],
            "chunks": manifest["chunk_count"],
            "manifest": str(args.output / "manifest.json"),
            "chunks_path": str(args.output / "chunks.json"),
            "page_quality_report": str(args.output / "page_quality_report.json"),
        }, indent=2))


if __name__ == "__main__":
    main()
