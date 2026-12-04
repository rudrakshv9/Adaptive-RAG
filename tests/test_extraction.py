import json

from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)


def main() -> None:
    from src.graph.extractor import extract_graph_data

    # Load document chunks
    with open(
        "data/processed/chunks.json",
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    # Extract from the first chunk only
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
    ) as progress:

        task = progress.add_task(
            "Sending chunk 1/1 to Gemini...",
            total=None,
        )

        result = extract_graph_data(chunks[0])

        progress.update(
            task,
            description="Extraction completed",
            total=1,
            completed=1,
        )

    # Handle successful extraction
    if result["status"] == "success":

        print("\nExtraction successful!")

        print("\nExtracted Graph Data:")
        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False,
            )
        )

        # Save successful result
        with open(
            "data/processed/graph_extraction_sample.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print("\nExtraction result saved successfully.")

    # Handle failed extraction
    else:

        print("\nExtraction failed!")

        print("Chunk ID:", result["chunk_id"])
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Error:", result["error"])
        print("Attempts:", result["attempts"])

    print("\nExtraction test completed.")


if __name__ == "__main__":
    main()
