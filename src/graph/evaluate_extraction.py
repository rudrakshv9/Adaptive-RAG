import argparse
import json
import re
from pathlib import Path


def normalize(value):
    """Normalize text for strict, case-insensitive comparison."""
    value = str(value or "").lower().strip()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def relationship_key(relationship):
    return (
        normalize(relationship.get("source")),
        normalize(relationship.get("relation")),
        normalize(relationship.get("target")),
    )


def collect_relationships(obj):
    """Recursively collect relationship dictionaries from extraction JSON."""
    relationships = []

    if isinstance(obj, dict):
        if all(key in obj for key in ("source", "target", "relation")):
            relationships.append(obj)
        else:
            for value in obj.values():
                relationships.extend(collect_relationships(value))

    elif isinstance(obj, list):
        for item in obj:
            relationships.extend(collect_relationships(item))

    return relationships


def collect_chunk_texts(obj):
    """Recursively collect chunk text from chunks.json."""
    texts = []

    if isinstance(obj, dict):
        if isinstance(obj.get("text"), str):
            texts.append(obj["text"])

        for key, value in obj.items():
            if key != "text":
                texts.extend(collect_chunk_texts(value))

    elif isinstance(obj, list):
        for item in obj:
            texts.extend(collect_chunk_texts(item))

    return texts


def evidence_is_in_source(evidence, normalized_chunks):
    if not evidence:
        return False

    normalized_evidence = normalize(evidence)

    if not normalized_evidence:
        return False

    return any(
        normalized_evidence in chunk
        for chunk in normalized_chunks
    )


def evaluate_version(version, base, gold, chunk_texts):
    extraction_path = base / f"graph_extractions_{version}.json"

    extraction_data = json.loads(
        extraction_path.read_text(encoding="utf-8")
    )

    predictions = collect_relationships(extraction_data)

    gold_by_key = {
        relationship_key(item): item
        for item in gold
    }

    gold_keys = set(gold_by_key)

    normalized_chunks = [
        normalize(text)
        for text in chunk_texts
    ]

    matched = {}
    false_positives = []

    for prediction in predictions:
        key = relationship_key(prediction)

        if key in gold_keys and key not in matched:
            matched[key] = prediction
        else:
            false_positives.append({
                "source": prediction.get("source"),
                "relation": prediction.get("relation"),
                "target": prediction.get("target"),
                "evidence": prediction.get("evidence", ""),
                "reason": (
                    "Duplicate prediction"
                    if key in matched
                    else "Not present in gold dataset"
                ),
                "evidence_in_source": evidence_is_in_source(
                    prediction.get("evidence", ""),
                    normalized_chunks,
                ),
            })

    false_negatives = [
        gold_by_key[key]
        for key in gold_keys
        if key not in matched
    ]

    true_positives = len(matched)
    fp = len(false_positives)
    fn = len(false_negatives)

    precision = (
        true_positives / (true_positives + fp)
        if true_positives + fp else 0.0
    )

    recall = (
        true_positives / (true_positives + fn)
        if true_positives + fn else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    matched_details = []

    for key, prediction in matched.items():
        matched_details.append({
            "source": prediction.get("source"),
            "relation": prediction.get("relation"),
            "target": prediction.get("target"),
            "evidence": prediction.get("evidence", ""),
            "evidence_in_source": evidence_is_in_source(
                prediction.get("evidence", ""),
                normalized_chunks,
            ),
        })

    evidence_valid_count = sum(
        item["evidence_in_source"]
        for item in matched_details
    )

    evidence_validity = (
        evidence_valid_count / true_positives
        if true_positives else 0.0
    )

    return {
        "version": version,
        "extraction_file": str(extraction_path),
        "gold_relationship_count": len(gold),
        "predicted_relationship_count": len(predictions),
        "true_positives": true_positives,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "matched_evidence_in_source": evidence_valid_count,
        "matched_evidence_validity": round(evidence_validity, 4),
        "matched": matched_details,
        "false_positive_details": false_positives,
        "false_negative_details": false_negatives,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate GraphRAG relationship extraction."
    )

    parser.add_argument(
        "--corpus",
        default="data/corpora/synthetic_ocr_test",
    )

    parser.add_argument(
        "--versions",
        nargs="+",
        default=["v5", "v6"],
    )

    args = parser.parse_args()

    base = Path(args.corpus)

    gold_path = base / "gold_relationships.json"
    chunks_path = base / "chunks.json"

    gold_data = json.loads(
        gold_path.read_text(encoding="utf-8")
    )

    chunks_data = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )

    gold = gold_data["relationships"]
    chunk_texts = collect_chunk_texts(chunks_data)

    results = {}

    for version in args.versions:
        report = evaluate_version(
            version,
            base,
            gold,
            chunk_texts,
        )

        results[version] = report

        print(f"\n{'=' * 18} {version.upper()} {'=' * 18}")
        print(f"Gold relationships : {report['gold_relationship_count']}")
        print(f"Predicted          : {report['predicted_relationship_count']}")
        print(f"True positives     : {report['true_positives']}")
        print(f"False positives    : {report['false_positives']}")
        print(f"False negatives    : {report['false_negatives']}")
        print(f"Precision          : {report['precision']:.4f}")
        print(f"Recall             : {report['recall']:.4f}")
        print(f"F1                 : {report['f1']:.4f}")
        print(
            "Evidence validity  : "
            f"{report['matched_evidence_validity']:.4f}"
        )

    output_dir = base / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "relationship_evaluation.json"

    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nEvaluation report saved: {output_path}")


if __name__ == "__main__":
    main()