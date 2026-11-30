"""PDF text extraction with page-level quality reporting and optional OCR."""

from __future__ import annotations

import shutil
import os
from pathlib import Path

import pymupdf

MIN_TEXT_CHARACTERS = 40
MIN_TEXT_WORDS = 6


def _configure_tesseract() -> str | None:
    """Find Tesseract and expose its executable/data directory to PyMuPDF."""
    configured = os.getenv("TESSERACT_CMD")
    candidates = []
    if configured:
        configured_path = Path(configured).expanduser()
        if configured_path.is_file():
            candidates.append(configured_path)
        else:
            located = shutil.which(configured)
            if located:
                candidates.append(Path(located))

    path_executable = shutil.which("tesseract")
    if path_executable:
        candidates.append(Path(path_executable))

    program_files = os.getenv("ProgramW6432") or os.getenv("ProgramFiles")
    if program_files:
        candidates.append(Path(program_files) / "Tesseract-OCR" / "tesseract.exe")
    candidates.append(Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"))

    executable = next((candidate for candidate in candidates if candidate.is_file()), None)
    if executable is None:
        return None

    executable_dir = str(executable.parent)
    path_entries = os.getenv("PATH", "").split(os.pathsep)
    if executable_dir.casefold() not in {entry.casefold() for entry in path_entries}:
        os.environ["PATH"] = executable_dir + os.pathsep + os.getenv("PATH", "")
    tessdata = executable.parent / "tessdata"
    if tessdata.is_dir() and not os.getenv("TESSDATA_PREFIX"):
        os.environ["TESSDATA_PREFIX"] = str(tessdata)
    return str(executable)


def is_tesseract_available() -> bool:
    return _configure_tesseract() is not None


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _text_quality(text: str) -> str:
    if not text:
        return "no_text"
    if len(text) < MIN_TEXT_CHARACTERS or len(text.split()) < MIN_TEXT_WORDS:
        return "low_text"
    if "\ufffd" in text:
        return "suspect_text"
    return "ok"


def _quality_score(text: str) -> tuple[int, int, int]:
    quality = _text_quality(text)
    quality_rank = {"no_text": 0, "low_text": 1, "suspect_text": 1, "ok": 2}[quality]
    return quality_rank, len(text.split()), len(text)


def _layout_sorted_text(page) -> str:
    """Recover text in reading order from native text blocks when possible."""
    blocks = page.get_text("blocks", sort=True)
    return _normalize_text(" ".join(
        str(block[4]) for block in blocks
        if len(block) > 6 and block[6] == 0 and isinstance(block[4], str)
    ))


def extract_pdf_pages(
    file_path: str | Path,
    *,
    ocr_fallback: bool = False,
    ocr_language: str = "eng",
    ocr_dpi: int = 300,
) -> list[dict]:
    """Extract every page and report native/layout/OCR quality per page.

    Native text remains the default. Sparse pages get a sorted-block layout
    attempt; optional OCR is limited to pages that remain sparse or suspect.
    OCR text replaces native text only when it improves the quality score.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")
    if ocr_dpi < 72:
        raise ValueError("OCR DPI must be at least 72.")

    tesseract_available = _configure_tesseract() is not None if ocr_fallback else False
    pages = []
    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            native_text = _normalize_text(page.get_text("text"))
            chosen_text = native_text
            extraction_method = "native"
            native_quality = _text_quality(native_text)

            if native_quality != "ok":
                layout_text = _layout_sorted_text(page)
                if _quality_score(layout_text) > _quality_score(chosen_text):
                    chosen_text = layout_text
                    extraction_method = "layout_sorted"

            image_count = len(page.get_images(full=True))
            drawing_count = len(page.get_drawings())
            needs_ocr = _text_quality(chosen_text) != "ok"
            ocr_status = "not_needed" if not needs_ocr else "not_requested"
            ocr_text = ""
            ocr_error = None

            if needs_ocr and ocr_fallback:
                if not tesseract_available:
                    ocr_status = "engine_unavailable"
                elif image_count or drawing_count:
                    try:
                        textpage = page.get_textpage_ocr(
                            language=ocr_language,
                            dpi=ocr_dpi,
                            full=True,
                        )
                        ocr_text = _normalize_text(
                            page.get_text("text", textpage=textpage)
                        )
                        if _quality_score(ocr_text) > _quality_score(chosen_text):
                            chosen_text = ocr_text
                            extraction_method = "tesseract_ocr"
                            ocr_status = "used"
                        else:
                            ocr_status = "no_improvement"
                    except Exception as error:  # OCR is optional and must not stop ingestion.
                        ocr_status = "failed"
                        ocr_error = str(error)
                else:
                    ocr_status = "no_visual_content"

            record = {
                "source": path.name,
                "page": page_number,
                "text": chosen_text,
                "native_text_chars": len(native_text),
                "native_word_count": len(native_text.split()),
                "text_chars": len(chosen_text),
                "word_count": len(chosen_text.split()),
                "image_count": image_count,
                "drawing_count": drawing_count,
                "quality": _text_quality(chosen_text),
                "extraction_method": extraction_method,
                "needs_ocr": needs_ocr,
                "ocr_status": ocr_status,
                "ocr_text_chars": len(ocr_text),
            }
            if ocr_error:
                record["ocr_error"] = ocr_error
            pages.append(record)
    return pages


def load_pdf(file_path: str, *, ocr_fallback: bool = False) -> list[dict]:
    """Extract non-empty PDF pages while preserving the legacy return shape."""
    path = Path(file_path)
    return [
        {"source": path.name, "page": page["page"], "text": page["text"]}
        for page in extract_pdf_pages(path, ocr_fallback=ocr_fallback)
        if page["text"]
    ]
