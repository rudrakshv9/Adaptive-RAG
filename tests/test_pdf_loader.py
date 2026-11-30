import pymupdf
import pytest

from src.ingestion import pdf_loader


def _write_pdf(path, text=None):
    """Create a minimal PDF for extraction tests."""
    path.parent.mkdir(parents=True, exist_ok=True)

    document = pymupdf.open()
    page = document.new_page()

    if text:
        page.insert_text((72, 72), text)

    document.save(path)
    document.close()


def test_native_text_extraction_does_not_require_ocr(tmp_path, monkeypatch):
    pdf_path = tmp_path / "native.pdf"
    expected_text = (
        "The hydraulic system transfers pressure "
        "through the actuator control assembly."
    )
    _write_pdf(pdf_path, expected_text)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("OCR should not be called.")

    monkeypatch.setattr(
        pdf_loader,
        "_configure_tesseract",
        lambda: fail_if_called(),
    )

    pages = pdf_loader.extract_pdf_pages(pdf_path)

    assert len(pages) == 1
    assert pages[0]["text"] == expected_text
    assert pages[0]["extraction_method"] == "native"
    assert pages[0]["quality"] == "ok"
    assert pages[0]["ocr_status"] == "not_needed"


def test_ocr_is_not_requested_by_default(tmp_path, monkeypatch):
    pdf_path = tmp_path / "sparse.pdf"
    _write_pdf(pdf_path, "Short text.")

    monkeypatch.setattr(
        pdf_loader,
        "_configure_tesseract",
        lambda: (_ for _ in ()).throw(
            AssertionError("Tesseract should not be configured.")
        ),
    )

    pages = pdf_loader.extract_pdf_pages(pdf_path)

    assert pages[0]["needs_ocr"] is True
    assert pages[0]["ocr_status"] == "not_requested"


def test_ocr_replaces_low_quality_text_when_it_improves_result(
    tmp_path, monkeypatch
):
    pdf_path = tmp_path / "scanned.pdf"
    _write_pdf(pdf_path, "Short text.")

    monkeypatch.setattr(
        pdf_loader,
        "_configure_tesseract",
        lambda: "tesseract.exe",
    )

    def fake_get_textpage_ocr(self, **kwargs):
        assert kwargs["language"] == "eng"
        assert kwargs["dpi"] == 300
        assert kwargs["full"] is True
        return object()

    monkeypatch.setattr(
        pymupdf.Page,
        "get_textpage_ocr",
        fake_get_textpage_ocr,
    )

    original_get_text = pymupdf.Page.get_text

    def fake_get_text(self, *args, **kwargs):
        if kwargs.get("textpage") is not None:
            return (
                "The scanned document describes the hydraulic "
                "system and its actuator control assembly."
            )
        return original_get_text(self, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", fake_get_text)

    monkeypatch.setattr(
        pymupdf.Page,
        "get_images",
        lambda self, full=True: [(1,)],
    )

    pages = pdf_loader.extract_pdf_pages(pdf_path, ocr_fallback=True)

    assert pages[0]["extraction_method"] == "tesseract_ocr"
    assert pages[0]["ocr_status"] == "used"
    assert pages[0]["quality"] == "ok"
    assert pages[0]["ocr_text_chars"] > 0
    assert "hydraulic system" in pages[0]["text"]


def test_ocr_failure_does_not_stop_extraction(tmp_path, monkeypatch):
    pdf_path = tmp_path / "ocr_failure.pdf"
    _write_pdf(pdf_path, "Short text.")

    monkeypatch.setattr(
        pdf_loader,
        "_configure_tesseract",
        lambda: "tesseract.exe",
    )
    monkeypatch.setattr(
        pymupdf.Page,
        "get_images",
        lambda self, full=True: [(1,)],
    )
    monkeypatch.setattr(
        pymupdf.Page,
        "get_textpage_ocr",
        lambda self, **kwargs: (_ for _ in ()).throw(
            RuntimeError("Simulated OCR failure")
        ),
    )

    pages = pdf_loader.extract_pdf_pages(pdf_path, ocr_fallback=True)

    assert len(pages) == 1
    assert pages[0]["text"] == "Short text."
    assert pages[0]["ocr_status"] == "failed"
    assert pages[0]["ocr_error"] == "Simulated OCR failure"


def test_ocr_is_skipped_when_no_visual_content_exists(tmp_path, monkeypatch):
    pdf_path = tmp_path / "text_only_sparse.pdf"
    _write_pdf(pdf_path, "Short text.")

    monkeypatch.setattr(
        pdf_loader,
        "_configure_tesseract",
        lambda: "tesseract.exe",
    )

    pages = pdf_loader.extract_pdf_pages(pdf_path, ocr_fallback=True)

    assert pages[0]["ocr_status"] == "no_visual_content"
    assert pages[0]["extraction_method"] == "native"


def test_ocr_engine_unavailable_is_reported(tmp_path, monkeypatch):
    pdf_path = tmp_path / "unavailable.pdf"
    _write_pdf(pdf_path, "Short text.")

    monkeypatch.setattr(
        pdf_loader,
        "_configure_tesseract",
        lambda: None,
    )

    pages = pdf_loader.extract_pdf_pages(pdf_path, ocr_fallback=True)

    assert pages[0]["ocr_status"] == "engine_unavailable"


def test_invalid_pdf_inputs_are_rejected(tmp_path):
    missing_path = tmp_path / "missing.pdf"
    text_path = tmp_path / "document.txt"
    text_path.write_text("Not a PDF.", encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        pdf_loader.extract_pdf_pages(missing_path)

    with pytest.raises(ValueError, match="Only PDF files"):
        pdf_loader.extract_pdf_pages(text_path)

    valid_pdf = tmp_path / "valid.pdf"
    _write_pdf(valid_pdf, "Valid document text.")

    with pytest.raises(ValueError, match="at least 72"):
        pdf_loader.extract_pdf_pages(valid_pdf, ocr_dpi=50)


def test_load_pdf_preserves_legacy_return_shape(tmp_path):
    pdf_path = tmp_path / "legacy.pdf"
    _write_pdf(pdf_path, "The aircraft uses an advanced hydraulic control system.")

    pages = pdf_loader.load_pdf(pdf_path)

    assert len(pages) == 1
    assert set(pages[0]) == {"source", "page", "text"}
