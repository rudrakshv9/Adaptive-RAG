
import json

import pytest
import pymupdf

from src.ingestion import corpus
from src.ingestion.corpus import ingest_corpus


def _write_pdf(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    document.save(path)
    document.close()


def _mock_ocr_page():
    return {
        "source": "manual.pdf",
        "page": 1,
        "text": (
            "The hydraulic system transfers pressure through "
            "the actuator control assembly."
        ),
        "native_text_chars": 10,
        "native_word_count": 2,
        "text_chars": 90,
        "word_count": 13,
        "image_count": 1,
        "drawing_count": 0,
        "quality": "ok",
        "extraction_method": "tesseract_ocr",
        "needs_ocr": True,
        "ocr_status": "used",
        "ocr_text_chars": 90,
    }


def test_ingests_multiple_pdfs_with_unique_stable_ids_and_separate_outputs(
    tmp_path,
):
    source_root = tmp_path / "documents"
    _write_pdf(
        source_root / "north" / "manual.pdf",
        "Hydraulic pumps deliver pressure to the actuator.",
    )
    _write_pdf(
        source_root / "south" / "manual.pdf",
        "Solar panels convert sunlight into electrical power.",
    )

    output_dir = tmp_path / "corpora" / "trial"

    manifest = ingest_corpus(
        source_root,
        output_dir,
        chunk_size=20,
        overlap=2,
    )

    chunks = json.loads(
        (output_dir / "chunks.json").read_text(encoding="utf-8")
    )
    first_chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    assert manifest["document_count"] == 2
    assert manifest["chunk_count"] == 2
    assert len(set(first_chunk_ids)) == 2
    assert {chunk["source"] for chunk in chunks} == {
        "north/manual.pdf",
        "south/manual.pdf",
    }
    assert len({chunk["document_id"] for chunk in chunks}) == 2

    reloaded = ingest_corpus(
        source_root,
        output_dir,
        chunk_size=20,
        overlap=2,
    )

    chunks_again = json.loads(
        (output_dir / "chunks.json").read_text(encoding="utf-8")
    )

    assert reloaded["document_count"] == 2
    assert [chunk["chunk_id"] for chunk in chunks_again] == first_chunk_ids


def test_ingestion_rejects_output_nested_under_input(tmp_path):
    source_root = tmp_path / "documents"
    _write_pdf(source_root / "manual.pdf", "A test page.")

    with pytest.raises(
        ValueError,
        match="inside the PDF input directory",
    ):
        ingest_corpus(source_root, source_root / "corpus")


def test_ocr_metadata_is_preserved_in_quality_report(
    tmp_path,
    monkeypatch,
):
    source_root = tmp_path / "documents"
    _write_pdf(source_root / "manual.pdf", "Original PDF text.")

    output_dir = tmp_path / "corpus"
    received_arguments = {}

    def fake_extract_pdf_pages(pdf_path, **kwargs):
        received_arguments.update(kwargs)
        return [_mock_ocr_page()]

    monkeypatch.setattr(
        corpus,
        "extract_pdf_pages",
        fake_extract_pdf_pages,
    )
    monkeypatch.setattr(
        corpus,
        "is_tesseract_available",
        lambda: True,
    )

    manifest = ingest_corpus(
        source_root,
        output_dir,
        ocr_fallback=True,
    )

    assert received_arguments["ocr_fallback"] is True
    assert received_arguments["ocr_dpi"] == 300

    report = json.loads(
        (output_dir / "page_quality_report.json").read_text(
            encoding="utf-8"
        )
    )

    assert report["ocr_fallback_enabled"] is True
    assert report["ocr_engine_available"] is True
    assert report["summary"]["ocr_pages_used"] == 1

    page = report["documents"][0]["pages"][0]

    assert page["extraction_method"] == "tesseract_ocr"
    assert page["ocr_status"] == "used"
    assert page["ocr_text_chars"] == 90

    assert manifest["documents"][0]["ocr_pages_used"] == 1


def test_quality_report_only_does_not_modify_existing_corpus(
    tmp_path,
    monkeypatch,
):
    source_root = tmp_path / "documents"
    _write_pdf(source_root / "manual.pdf", "Original PDF text.")

    output_dir = tmp_path / "corpus"
    output_dir.mkdir()

    chunks_path = output_dir / "chunks.json"
    manifest_path = output_dir / "manifest.json"

    chunks_path.write_text(
        '[{"chunk_id": "existing"}]',
        encoding="utf-8",
    )
    manifest_path.write_text(
        '{"corpus_id": "existing"}',
        encoding="utf-8",
    )

    original_chunks = chunks_path.read_bytes()
    original_manifest = manifest_path.read_bytes()

    monkeypatch.setattr(
        corpus,
        "extract_pdf_pages",
        lambda *args, **kwargs: [_mock_ocr_page()],
    )
    monkeypatch.setattr(
        corpus,
        "is_tesseract_available",
        lambda: True,
    )

    result = ingest_corpus(
        source_root,
        output_dir,
        ocr_fallback=True,
        quality_report_only=True,
    )

    assert result["report_type"] == "page_extraction_quality"
    assert result["summary"]["ocr_pages_used"] == 1

    assert chunks_path.read_bytes() == original_chunks
    assert manifest_path.read_bytes() == original_manifest

    assert (output_dir / "page_quality_report.json").exists()


def test_ocr_ingestion_rejects_existing_corpus(tmp_path):
    source_root = tmp_path / "documents"
    _write_pdf(source_root / "manual.pdf", "Original PDF text.")

    output_dir = tmp_path / "corpus"
    output_dir.mkdir()

    chunks_path = output_dir / "chunks.json"
    chunks_path.write_text(
        '[{"chunk_id": "existing"}]',
        encoding="utf-8",
    )

    original_chunks = chunks_path.read_bytes()

    with pytest.raises(ValueError, match="new output directory"):
        ingest_corpus(
            source_root,
            output_dir,
            ocr_fallback=True,
        )

    assert chunks_path.read_bytes() == original_chunks
    assert not (output_dir / "manifest.json").exists()
