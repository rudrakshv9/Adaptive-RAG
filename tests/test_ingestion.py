import json

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents


PDF_PATH = "data/documents/SR-71.pdf"


def main() -> None:
    pages = load_pdf(PDF_PATH)

    chunks = chunk_documents(
        pages,
        chunk_size=500,
        overlap=100,
    )

    print(f"Pages extracted: {len(pages)}")
    print(f"Chunks generated: {len(chunks)}")

    print("\nFirst chunk:")
    print(json.dumps(chunks[0], indent=4, ensure_ascii=False))

    with open(
        "data/processed/chunks.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("\nChunks saved successfully.")


if __name__ == "__main__":
    main()
