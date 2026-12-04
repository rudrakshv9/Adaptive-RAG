
import argparse
import hashlib
import json
import math
import os
import re
import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

from src.ingestion.document_structure import prepare_graph_extraction_chunks

from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MODEL = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
client = None


def _get_model(model: str | None = None) -> str:
    """Resolve the extraction model lazily when no explicit model is passed."""
    if model:
        return model
    if MODEL != DEFAULT_MODEL:
        return MODEL
    load_dotenv()
    return os.getenv("GEMINI_MODEL", MODEL)


def get_client(provided_client=None):
    """Return an injected/monkeypatched client or lazily create a Gemini client."""
    if provided_client is not None:
        return provided_client
    if client is not None:
        return client
    load_dotenv()
    return genai.Client()

MAX_ATTEMPTS = 4
MAX_WORKERS = 1

REQUEST_INTERVAL_SECONDS = 4.5

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.json"
GRAPH_CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "graph_extraction_chunks.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "extractions.json"

console = Console()


# ==================================================
# 2. REQUEST RATE LIMITER
# ==================================================

_request_lock = threading.Lock()
_next_request_time = 0.0


def wait_for_request_slot() -> None:
    """
    Ensure a minimum interval between Gemini request starts.

    The lock coordinates requests across worker threads.
    """

    global _next_request_time

    with _request_lock:

        current_time = time.monotonic()

        wait_time = _next_request_time - current_time

        if wait_time > 0:
            time.sleep(wait_time)

        _next_request_time = (
            time.monotonic() + REQUEST_INTERVAL_SECONDS
        )


# ==================================================
# 3. EXTRACTION PROMPT
# ==================================================

EXTRACTION_PROMPT = """
You are an information extraction system for a knowledge graph.

Extract entities and relationships from the supplied text.

Rules:
1. Extract only information explicitly supported by the text.
2. Do not invent entities or relationships.
3. Use consistent, concise entity names.
4. Entity types may include PERSON, ORGANIZATION, AIRCRAFT,
   TECHNOLOGY, LOCATION, EVENT, CONCEPT, or OTHER.
5. Relationships must describe meaningful connections.
6. Relationship source and target must match extracted entity names.
7. If no entities or relationships are found, return empty lists.
8. Do not infer employment, affiliation, ownership,
   authorship, or publishing relationships unless explicitly stated.
9. Every relationship must be directly supported by the supplied text.
10. Do not use external knowledge to complete missing information.
11. If a relationship is uncertain, omit it.
12. Every relationship MUST include an "evidence" field containing
    an exact, continuous quotation copied from the supplied text.
13. Do not paraphrase or rewrite the evidence quotation.
14. If you cannot provide an exact supporting quotation, omit
    the relationship entirely.
15. Both relationship endpoints must be entities extracted
    from the same supplied text.
16. Relationship source and target names must exactly match the names
    used in the extracted entities list.
17. Entity names must use the actual wording present in the source text.
    Do not expand or invent names that are not supported by the text.
18. Every relationship's evidence quotation must explicitly mention
    both its source and target entities. A quotation that mentions
    only one endpoint is insufficient.
19. Do not create self-referential relationships where source and
    target are the same entity.
20. Do not infer a relationship merely because two entities appear
    in the same sentence or paragraph. The quoted evidence must
    directly express the stated relationship.
21. Extract all meaningful entities that participate in relationships,
    not just the main components or named system components.
22. Relationship targets must also be represented in the entities list.
    For example, if the text says "the regulator maintains system
    pressure", extract both "pressure regulator" and "system pressure".
23. Extract meaningful objects, materials, fluids, quantities,
    operating parameters, and internal components when they are
    explicitly involved in relationships.
24. Do not replace a specific relationship target with a broader
    system-level entity. Extract the actual object described in
    the source sentence.
25. Extract the relationship's source and target from the same
    supporting statement. Never connect two entities merely because
    they belong to the same system.
26. Before returning the JSON, verify that every relationship:
    - Has two distinct entities.
    - Uses names present in the entities list.
    - Has an evidence quotation containing both endpoint names.
    - Expresses a relationship directly supported by that quotation.
27. Do not create a relationship whose source and target are the
    same entity. If the text describes an entity's properties or
    internal composition, extract the relevant internal component
    as the target entity instead.
28. A relationship must represent a direct semantic connection expressed
    by the sentence, not merely a connection inferred from nearby nouns.
29. Preserve the meaning and direction of prepositions in relationships.
    For example:
    "The pump draws hydraulic fluid from the reservoir."
    Correct: Pump DRAWS_FROM Reservoir.
    Incorrect: Pump DRAWS Reservoir.
30. Do not infer CONTAINS, HAS_COMPONENT, USES, or similar relationships
    merely because two entities occur in the same sentence.
31. Distinguish an entity's role in a sentence:
    - A component mentioned as the object of an action can be a target.
    - A component mentioned as the instrument or mechanism of an action
      should not automatically become the target of that action.
    - A component mentioned only as an alternative or separator should
      not automatically be extracted as something the source contains.
32. For sentences containing multiple clauses, extract relationships
    separately for each clause. Do not transfer a predicate from one
    clause to entities mentioned in another clause.
33. Use specific relation labels that preserve the actual action and
    direction, including meaningful prepositions where appropriate.
    Avoid generic labels when a more precise label is supported.
34. Before returning a relationship, verify that its source, predicate,
    and target form a meaningful statement when read together.
    If the triple changes the meaning of the original sentence, omit it.
35. Extract meaningful diagnostic concepts, symptoms, conditions, causes,
    observations, and evidence types in addition to physical components.
36. Preserve uncertainty and modality in relationships:
    - "may result from" must not become "caused by".
    - "may be caused by" must not become "causes".
    - "can result from" must not become "results from".
    - "is a reason for further investigation" must not become "proves".
37. For diagnostic statements, represent possible causes as conditional
    relationships. Use relation labels such as MAY_RESULT_FROM,
    MAY_BE_CAUSED_BY, or INDICATES_FURTHER_INVESTIGATION where supported.
38. Do not treat diagnostic possibilities as confirmed failures.
    Preserve the distinction between a possible cause, an observed symptom,
    and a verified fault.
39. Extract meaningful entries from structured tables. Preserve the
    association between each observation, possible area, and evidence
    to collect. Do not create relationships by combining unrelated rows
    or columns.
40. Do not extract generic instructional words or headings as entities
    unless they represent a meaningful technical concept.
41. Extract complete, meaningful noun phrases. Preserve qualifiers that
    change the technical meaning of an entity. For example:
    - "slow actuator response", not merely "slow actuator".
    - "actuator control valve that does not seal correctly", not merely
      "actuator control valve".
    - "mechanical load exceeding the expected range", not merely
      "mechanical load".
42. Do not interpret alternative components joined by "or" as components
    that are simultaneously present. Preserve the alternative relationship
    when the distinction matters.
43. Do not infer physical containment from a sentence that merely describes
    separation, interaction, or proximity. A CONTAINS relationship requires
    direct textual support for containment.
44. When a sentence describes a process involving multiple objects,
    identify the actual grammatical role of each object before creating
    relationships. Do not create additional edges simply because an entity
    appears in the same sentence.
45. Prefer the most informative evidence quotation available in the chunk.
    If a later sentence explicitly describes an operation, prefer it over
    an earlier sentence that only implies the operation.

Example A:

Source text:
"The pressure regulator maintains system pressure within
the specified operating band."

Entities:
- Pressure regulator
- System pressure

Relationship:
Pressure regulator --MAINTAINS--> System pressure

Evidence:
"The pressure regulator maintains system pressure within
the specified operating band."


Example B:

Source text:
"The accumulator contains a gas precharge separated from
hydraulic fluid by a bladder or piston."

Entities:
- Accumulator
- Gas precharge
- Hydraulic fluid
- Bladder
- Piston

Relationship:
Accumulator --CONTAINS--> Gas precharge

Evidence:
"The accumulator contains a gas precharge separated from
hydraulic fluid by a bladder or piston."


Example C:

Source text:
"The reservoir provides a supply of fluid and space
for thermal expansion."

Entities:
- Reservoir
- Fluid
- Thermal expansion

Relationship:
Reservoir --PROVIDES--> Fluid

Evidence:
"The reservoir provides a supply of fluid and space
for thermal expansion."


Incorrect extraction:
Reservoir --PROVIDES--> Reservoir

Reason:
An entity must never be used as both endpoints of a
relationship describing its contents or properties.

Return only valid JSON in this structure:

{
    "entities": [
        {
            "name": "Entity name",
            "type": "ENTITY_TYPE",
            "description": "Short description"
        }
    ],
    "relationships": [
        {
            "source": "Entity name",
            "relation": "RELATIONSHIP_TYPE",
            "target": "Entity name",
            "description": "Explanation of the relationship",
            "evidence": "Exact supporting quotation from the source text"
        }
    ]
}
"""

_GROUP_OUTPUT_MARKER = "Return only valid JSON in this structure:"

_GROUP_OUTPUT_INSTRUCTIONS = r"""
Treat every supplied chunk as an independent input. Never combine facts,
entities, or relationships across chunks. For each input chunk, return one
result using that exact chunk_id. Do not omit chunks or invent chunk IDs.

Every relationship must contain an exact, continuous quotation copied
from that specific chunk's text. Do not paraphrase the quotation.
If a relationship cannot be supported by an exact quotation, omit it.
Both relationship endpoints must be entities extracted from that chunk.

Return only valid JSON in this structure:
{
  "results": [
    {
      "chunk_id": "exact input chunk ID",
      "entities": [
        {
          "name": "Entity name",
          "type": "ENTITY_TYPE",
          "description": "Short description"
        }
      ],
      "relationships": [
        {
          "source": "Entity name",
          "relation": "RELATIONSHIP_TYPE",
          "target": "Entity name",
          "description": "Explanation of the relationship",
          "evidence": "Exact supporting quotation from this chunk"
        }
      ]
    }
  ]
}
"""

GROUP_EXTRACTION_PROMPT = (
    EXTRACTION_PROMPT.split(_GROUP_OUTPUT_MARKER, 1)[0]
    + _GROUP_OUTPUT_INSTRUCTIONS
)

MAX_GROUP_SIZE = 4

def normalize_whitespace(value: str) -> str:
    """Collapse consecutive whitespace into single spaces."""
    return re.sub(r"\s+", " ", value).strip()


def validate_extraction_payload(
    payload: dict,
    chunk: dict,
) -> dict:
    """
    Validate extracted entities and relationships against their source chunk.

    Relationships must:
    - Have valid source, target, and relation fields.
    - Reference entities extracted from the same chunk.
    - Include an exact supporting quotation from the chunk.
    - Mention both endpoints in that quotation.
    - Not connect an entity to itself.

    Invalid individual relationships are rejected without discarding
    otherwise valid relationships or the entire chunk.
    """

    if not isinstance(payload, dict):
        raise ValueError("Extraction payload must be a JSON object.")

    entities = payload.get("entities", [])
    relationships = payload.get("relationships", [])

    if not isinstance(entities, list):
        raise ValueError("'entities' must be a list.")

    if not isinstance(relationships, list):
        raise ValueError("'relationships' must be a list.")

    valid_entities = []
    rejected_entities = []
    entity_names = set()

    for entity in entities:
        if not isinstance(entity, dict):
            rejected_entities.append({
                "entity": entity,
                "reason": "Entity is not a dictionary.",
            })
            continue

        name = entity.get("name")

        if not isinstance(name, str) or not name.strip():
            rejected_entities.append({
                "entity": entity,
                "reason": "Entity has a missing or invalid name.",
            })
            continue

        normalized_name = normalize_whitespace(name).casefold()

        if normalized_name in entity_names:
            rejected_entities.append({
                "entity": entity,
                "reason": "Duplicate entity name.",
            })
            continue

        entity_names.add(normalized_name)
        valid_entities.append(entity)

    source_text = normalize_whitespace(chunk["text"]).casefold()

    valid_relationships = []
    rejected_relationships = []

    for relationship in relationships:
        if not isinstance(relationship, dict):
            rejected_relationships.append({
                "relationship": relationship,
                "reason": "Relationship is not a dictionary.",
            })
            continue

        source = relationship.get("source")
        target = relationship.get("target")
        relation = relationship.get("relation")
        evidence = relationship.get("evidence")

        reason = None

        if not isinstance(source, str) or not source.strip():
            reason = "Missing or invalid source."

        elif not isinstance(target, str) or not target.strip():
            reason = "Missing or invalid target."

        elif not isinstance(relation, str) or not relation.strip():
            reason = "Missing or invalid relation."

        elif not isinstance(evidence, str) or not evidence.strip():
            reason = "Missing or empty evidence quote."

        else:
            normalized_source = normalize_whitespace(source).casefold()
            normalized_target = normalize_whitespace(target).casefold()
            normalized_evidence = normalize_whitespace(evidence).casefold()

            if normalized_source == normalized_target:
                reason = "Self-referential relationship is not allowed."

            elif normalized_source not in entity_names:
                reason = "Source entity was not extracted from this chunk."

            elif normalized_target not in entity_names:
                reason = "Target entity was not extracted from this chunk."

            elif normalized_evidence not in source_text:
                reason = "Evidence quote does not appear in the source chunk."

            elif normalized_source not in normalized_evidence:
                reason = "Evidence quote does not mention the source entity."

            elif normalized_target not in normalized_evidence:
                reason = "Evidence quote does not mention the target entity."

        if reason:
            rejected_relationships.append({
                "relationship": relationship,
                "reason": reason,
            })
            continue

        valid_relationships.append(relationship)

    return {
        "entities": valid_entities,
        "relationships": valid_relationships,
        "validation": {
            "accepted_entity_count": len(valid_entities),
            "rejected_entity_count": len(rejected_entities),
            "accepted_relationship_count": len(valid_relationships),
            "rejected_relationship_count": len(rejected_relationships),
            "rejected_entities": rejected_entities,
            "rejected_relationships": rejected_relationships,
        },
    }


# ==================================================
# 4. RETRY UTILITIES
# ==================================================

def get_retry_delay(error: Exception) -> float:
    """
    Extract Gemini's suggested retry delay from an API error.

    Supports messages containing:
    - Please retry in 37.9s
    - retryDelay: 37s

    Adds a small safety margin.
    """

    error_text = str(error)

    patterns = [
        r"retry in\s+(\d+(?:\.\d+)?)\s*s",
        r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            error_text,
            re.IGNORECASE,
        )

        if match:
            return math.ceil(float(match.group(1))) + 2

    # If Gemini reports a per-minute quota error but
    # doesn't provide a retry duration, wait one minute.
    if "per minute" in error_text.lower():
        return 60

    return 60


def get_backoff_delay(attempt: int) -> int:
    """
    Exponential backoff for temporary server/connection errors.
    """

    return min(5 * (2 ** (attempt - 1)), 60)


# ==================================================
# 5. FAILURE RESPONSE
# ==================================================

def failure_result(
    chunk: dict,
    message: str,
    attempts: int,
) -> dict:
    """
    Standard failure response.
    """

    return {
        "status": "failed",
        "chunk_id": chunk["chunk_id"],
        "source": chunk["source"],
        "page": chunk["page"],
        "entities": [],
        "relationships": [],
        "error": message,
        "attempts": attempts,
    }


# ==================================================
# 6. SINGLE-CHUNK EXTRACTION
# ==================================================

def extract_graph_data(
    chunk: dict,
    model: str | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    client=None,
) -> dict:
    """
    Extract entities and relationships from one chunk.

    Handles:
    - Request pacing
    - 429 rate-limit errors
    - 503 temporary availability errors
    - Connection failures
    - Invalid JSON responses
    """

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    model = _get_model(model)
    active_client = get_client(client)

    retryable_server_errors = {500, 502, 503, 504}

    for attempt in range(1, max_attempts + 1):

        try:
            # Wait before starting the next API request.
            wait_for_request_slot()

            response = active_client.models.generate_content(
                model=model,
                contents=chunk["text"],
                config=types.GenerateContentConfig(
                    system_instruction=EXTRACTION_PROMPT,
                    response_mime_type="application/json",
                    thinking_config=types.ThinkingConfig(
                        thinking_level="MINIMAL"
                    ),
                    max_output_tokens=2048,
                    temperature=0,
                ),
            )

            if not response.text:
                return failure_result(
                    chunk,
                    "Gemini returned an empty response.",
                    attempt,
                )

            result = json.loads(response.text)

            validated = validate_extraction_payload(result, chunk)

            return {
                "status": "success",
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "entities": validated["entities"],
                "relationships": validated["relationships"],
                "validation": validated["validation"],
                "attempts": attempt,
            }

        except errors.APIError as error:

            error_code = getattr(error, "code", None)

            error_text = str(error).lower()

            # Retry temporary server-side failures.
            if error_code in retryable_server_errors:

                if attempt == max_attempts:
                    return failure_result(
                        chunk,
                        str(error),
                        attempt,
                    )

                wait_time = get_backoff_delay(attempt)

            # Retry 429 only when it is a rate-limit error.
            elif error_code == 429:

                is_rate_limit = (
                    "per minute" in error_text
                    or "retrydelay" in error_text
                    or "please retry in" in error_text
                )

                if not is_rate_limit:
                    return failure_result(
                        chunk,
                        str(error),
                        attempt,
                    )

                if attempt == max_attempts:
                    return failure_result(
                        chunk,
                        str(error),
                        attempt,
                    )

                wait_time = get_retry_delay(error)

            else:
                return failure_result(
                    chunk,
                    str(error),
                    attempt,
                )

            console.print(
                f"\n[yellow]Gemini API error ({error_code}). "
                f"Retrying in {wait_time} seconds "
                f"(attempt {attempt + 1}/{max_attempts})...[/yellow]"
            )

            time.sleep(wait_time)

        except (TimeoutError, ConnectionError) as error:

            if attempt == max_attempts:
                return failure_result(
                    chunk,
                    str(error),
                    attempt,
                )

            wait_time = get_backoff_delay(attempt)

            console.print(
                f"\n[yellow]Connection error. "
                f"Retrying in {wait_time} seconds...[/yellow]"
            )

            time.sleep(wait_time)

        except (json.JSONDecodeError, ValueError) as error:

            return failure_result(
                chunk,
                str(error),
                attempt,
            )

        except Exception as error:

            return failure_result(
                chunk,
                str(error),
                attempt,
            )

    return failure_result(
        chunk,
        "Maximum extraction attempts exceeded.",
        max_attempts,
    )


def group_pending_chunks(pending_chunks: list[tuple[dict, str]], group_size: int) -> list[list[tuple[dict, str]]]:
    """Group pending (chunk, fingerprint) pairs without changing their order."""
    if group_size < 1 or group_size > MAX_GROUP_SIZE:
        raise ValueError(f"group_size must be between 1 and {MAX_GROUP_SIZE}.")
    return [pending_chunks[start:start + group_size] for start in range(0, len(pending_chunks), group_size)]


def parse_batch_extraction_response(
    response_text: str,
    chunks: list[dict],
    attempt: int = 1,
) -> dict[str, dict]:
    """Validate and map grouped extraction results to their input chunks."""

    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Gemini returned an empty grouped response.")

    payload = json.loads(response_text)

    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("results"), list)
    ):
        raise ValueError(
            "Grouped response must contain a 'results' list."
        )

    expected = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    mapped = {}

    for item in payload["results"]:

        if not isinstance(item, dict):
            raise ValueError(
                "Every grouped result must be a JSON object."
            )

        chunk_id = item.get("chunk_id")

        if chunk_id not in expected:
            raise ValueError(
                f"Grouped response contains an unknown chunk_id: {chunk_id!r}"
            )

        if chunk_id in mapped:
            raise ValueError(
                f"Grouped response contains duplicate chunk_id: {chunk_id}"
            )

        chunk = expected[chunk_id]

        validated = validate_extraction_payload(item, chunk)

        mapped[chunk_id] = {
            "status": "success",
            "chunk_id": chunk_id,
            "source": chunk["source"],
            "page": chunk["page"],
            "entities": validated["entities"],
            "relationships": validated["relationships"],
            "validation": validated["validation"],
            "attempts": attempt,
        }

    missing = set(expected) - set(mapped)

    if missing:
        raise ValueError(
            f"Grouped response omitted chunk_id(s): {', '.join(sorted(missing))}"
        )

    return mapped


def _batch_failures(chunks: list[dict], message: str, attempts: int) -> dict[str, dict]:
    return {
        chunk["chunk_id"]: failure_result(chunk, message, attempts)
        for chunk in chunks
    }


def extract_graph_batch(
    chunks: list[dict],
    model: str | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    client=None,
) -> dict[str, dict]:
    """Extract independent per-chunk graph results in one synchronous request."""
    if not chunks:
        return {}
    if len(chunks) == 1:
        result = extract_graph_data(chunks[0], model, max_attempts, client=client)
        return {chunks[0]["chunk_id"]: result}
    if len(chunks) > MAX_GROUP_SIZE:
        raise ValueError(f"A grouped request may contain at most {MAX_GROUP_SIZE} chunks.")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    model = _get_model(model)
    active_client = get_client(client)
    input_payload = {
        "chunks": [
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
            }
            for chunk in chunks
        ]
    }
    contents = json.dumps(input_payload, ensure_ascii=False)
    retryable_server_errors = {500, 502, 503, 504}

    for attempt in range(1, max_attempts + 1):
        try:
            wait_for_request_slot()
            response = active_client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=GROUP_EXTRACTION_PROMPT,
                    response_mime_type="application/json",
                    thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
                    max_output_tokens=2048 * len(chunks),
                    temperature=0,
                ),
            )
            return parse_batch_extraction_response(response.text, chunks, attempt)
        except errors.APIError as error:
            error_code = getattr(error, "code", None)
            error_text = str(error).lower()
            if error_code in retryable_server_errors:
                if attempt == max_attempts:
                    return _batch_failures(chunks, str(error), attempt)
                wait_time = get_backoff_delay(attempt)
            elif error_code == 429 and any(
                marker in error_text
                for marker in ("per minute", "retrydelay", "please retry in")
            ):
                if attempt == max_attempts:
                    return _batch_failures(chunks, str(error), attempt)
                wait_time = get_retry_delay(error)
            else:
                return _batch_failures(chunks, str(error), attempt)
            console.print(
                f"\n[yellow]Gemini API error ({error_code}). Retrying in {wait_time} seconds "
                f"(attempt {attempt + 1}/{max_attempts})...[/yellow]"
            )
            time.sleep(wait_time)
        except (TimeoutError, ConnectionError) as error:
            if attempt == max_attempts:
                return _batch_failures(chunks, str(error), attempt)
            wait_time = get_backoff_delay(attempt)
            console.print(
                f"\n[yellow]Connection error. Retrying in {wait_time} seconds "
                f"(attempt {attempt + 1}/{max_attempts})...[/yellow]"
            )
            time.sleep(wait_time)
        except (json.JSONDecodeError, ValueError) as error:
            if len(chunks) > 1:
                console.print(
                    f"\n[yellow]Grouped response validation failed; "
                    f"splitting {len(chunks)} chunks into smaller requests.[/yellow]"
                )
                midpoint = len(chunks) // 2
                results = extract_graph_batch(chunks[:midpoint], model, max_attempts, client=client)
                results.update(extract_graph_batch(chunks[midpoint:], model, max_attempts, client=client))
                return results
            return _batch_failures(chunks, str(error), attempt)
        except Exception as error:
            return _batch_failures(chunks, str(error), attempt)

    return _batch_failures(chunks, "Maximum extraction attempts exceeded.", max_attempts)


# ==================================================
# 7. CHUNK FINGERPRINTING
# ==================================================

def get_chunk_fingerprint(
    chunk: dict,
    model: str = MODEL,
) -> str:
    """
    Generate a fingerprint using chunk text, model and prompt.
    """

    fingerprint_data = {
        "text": chunk["text"],
        "model": model,
        "prompt": EXTRACTION_PROMPT,
    }

    serialized = json.dumps(
        fingerprint_data,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# ==================================================
# 8. CACHE MANAGEMENT
# ==================================================

def load_cache(
    output_path: Path = OUTPUT_PATH,
) -> dict:
    """
    Load previously extracted graph data.
    """

    if not output_path.exists():
        return {
            "format_version": 1,
            "results": {},
        }

    try:
        with open(output_path, "r", encoding="utf-8") as file:
            cache = json.load(file)

        if not isinstance(cache, dict):
            raise ValueError("Invalid cache structure.")

        if not isinstance(cache.get("results"), dict):
            raise ValueError("Cache results must be a dictionary.")

        return cache

    except (json.JSONDecodeError, ValueError) as error:

        console.print(
            f"[yellow]Warning: Could not load cache: {error}[/yellow]"
        )

        console.print(
            "[yellow]Starting with an empty cache.[/yellow]"
        )

        return {
            "format_version": 1,
            "results": {},
        }


def save_cache(
    cache: dict,
    output_path: Path = OUTPUT_PATH,
) -> None:
    """
    Save extraction results using an atomic file replacement.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(
            cache,
            file,
            indent=4,
            ensure_ascii=False,
        )

    os.replace(temporary_path, output_path)


# ==================================================
# 9. CHUNK LOADING
# ==================================================

def load_chunks(
    chunks_path: Path = CHUNKS_PATH,
) -> list[dict]:
    """
    Load and validate chunks generated by ingestion.
    """

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}"
        )

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError(
            "chunks.json must contain a JSON list."
        )

    required_fields = {
        "chunk_id",
        "source",
        "page",
        "text",
    }

    for chunk in chunks:

        if not isinstance(chunk, dict):
            raise ValueError(
                "Every chunk must be a dictionary."
            )

        missing_fields = required_fields - chunk.keys()

        if missing_fields:
            raise ValueError(
                f"Chunk is missing fields: {missing_fields}"
            )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs found."
        )

    return chunks


# ==================================================
# 10. EXTRACTION SUMMARY
# ==================================================

def get_summary(
    results: dict,
    chunks: list[dict],
    cached_count: int = 0,
) -> dict:
    """
    Calculate extraction statistics.
    """

    successful = 0
    failed = 0

    for chunk in chunks:

        entry = results.get(chunk["chunk_id"])

        if not entry:
            failed += 1
            continue

        result = entry.get("result", {})

        if result.get("status") == "success":
            successful += 1
        else:
            failed += 1

    return {
        "total": len(chunks),
        "successful": successful,
        "failed": failed,
        "cached": cached_count,
    }


# ==================================================
# 11. BULK EXTRACTION
# ==================================================

def run_bulk_extraction(
    max_workers: int = MAX_WORKERS,
    max_attempts: int = MAX_ATTEMPTS,
    model: str | None = None,
    chunks_path: Path = CHUNKS_PATH,
    output_path: Path = OUTPUT_PATH,
    group_size: int = 1,
    client=None,
    progress_callback=None,
    cancel_event=None,
) -> dict:
    """
    Process all chunks with concurrency, pacing and caching.

    Successful extractions are cached.
    Failed extractions are retried on the next run.
    """

    if max_workers < 1:
        raise ValueError(
            "max_workers must be at least 1."
        )

    if max_attempts < 1:
        raise ValueError(
            "max_attempts must be at least 1."
        )
    if group_size < 1 or group_size > MAX_GROUP_SIZE:
        raise ValueError(f"group_size must be between 1 and {MAX_GROUP_SIZE}.")

    model = _get_model(model)
    source_chunks = load_chunks(chunks_path)
    chunks = prepare_graph_extraction_chunks(source_chunks)

    graph_chunks_path = (
        GRAPH_CHUNKS_PATH
        if chunks_path == CHUNKS_PATH
        else chunks_path.with_name("graph_extraction_chunks.json")
    )
    with open(graph_chunks_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    cache = load_cache(output_path)

    results = cache["results"]
    source_chunk_ids = {chunk["chunk_id"] for chunk in source_chunks}
    stale_chunk_ids = [chunk_id for chunk_id in results if chunk_id not in source_chunk_ids]
    for chunk_id in stale_chunk_ids:
        del results[chunk_id]

    pending_chunks = []
    cached_count = 0

    # Identify chunks requiring extraction.
    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        fingerprint = get_chunk_fingerprint(
            chunk,
            model,
        )

        cached_entry = results.get(chunk_id)

        if (
            cached_entry
            and cached_entry.get("fingerprint") == fingerprint
            and cached_entry.get("result", {}).get("status") == "success"
        ):
            cached_count += 1
            continue

        pending_chunks.append(
            (chunk, fingerprint)
        )

    console.print(
        "\n[bold cyan]Bulk Graph Extraction[/bold cyan]"
    )

    console.print(f"Total chunks: {len(chunks)}")
    console.print(f"Already cached: {cached_count}")
    console.print(f"Pending extraction: {len(pending_chunks)}")
    console.print(f"Concurrent requests: {max_workers}")
    console.print(f"Chunks per request: {group_size}")
    console.print(f"Pending model requests: {math.ceil(len(pending_chunks) / group_size)}")
    console.print(
        f"Request interval: {REQUEST_INTERVAL_SECONDS} seconds"
    )
    console.print(f"Maximum attempts: {max_attempts}")
    console.print(f"Model: {model}\n")

    if not pending_chunks:
        if stale_chunk_ids:
            save_cache(cache, output_path)

        console.print(
            "[green]All chunks have already been extracted.[/green]"
        )

        return get_summary(
            results,
            chunks,
            cached_count,
        )

    newly_successful = 0
    newly_failed = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:

        task = progress.add_task(
            "Extracting chunks...",
            total=len(pending_chunks),
        )

        pending_groups = group_pending_chunks(pending_chunks, group_size)
        processed = 0

        def _run_group(group_chunks_list):
            if cancel_event is not None and cancel_event.is_set():
                return None
            return extract_graph_batch(
                group_chunks_list,
                model,
                max_attempts,
                client=client,
            )

        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="gemini-extraction",
        ) as executor:

            future_to_group = {
                executor.submit(
                    _run_group,
                    [chunk for chunk, _ in group],
                ): group
                for group in pending_groups
            }

            for future in as_completed(future_to_group):
                group = future_to_group[future]
                group_chunks = [chunk for chunk, _ in group]
                fingerprints = {chunk["chunk_id"]: fingerprint for chunk, fingerprint in group}

                try:
                    extraction_results = future.result()
                except Exception as error:
                    extraction_results = _batch_failures(group_chunks, str(error), max_attempts)

                if extraction_results is None:
                    raise InterruptedError("Graph extraction cancelled.")

                for chunk in group_chunks:
                    chunk_id = chunk["chunk_id"]
                    extraction_result = extraction_results.get(chunk_id)
                    if extraction_result is None:
                        extraction_result = failure_result(
                            chunk,
                            "Grouped extraction returned no result for this chunk.",
                            max_attempts,
                        )

                    results[chunk_id] = {
                        "fingerprint": fingerprints[chunk_id],
                        "result": extraction_result,
                    }

                    # Checkpoint each chunk independently so completed results survive interruption.
                    save_cache(cache, output_path)
                    processed += 1
                    if extraction_result.get("status") == "success":
                        newly_successful += 1
                        status = "[green]SUCCESS[/green]"
                    else:
                        newly_failed += 1
                        status = "[red]FAILED[/red]"
                    progress.console.print(f"{chunk_id}: {status}")
                    progress.advance(task)
                    if progress_callback:
                        progress_callback(processed, len(pending_chunks), chunk_id, extraction_result.get("status"))

                if cancel_event is not None and cancel_event.is_set():
                    for pending_future in future_to_group:
                        pending_future.cancel()
                    raise InterruptedError("Graph extraction cancelled.")

    summary = get_summary(
        results,
        chunks,
        cached_count,
    )

    console.print(
        "\n[bold cyan]Extraction Summary[/bold cyan]"
    )

    console.print(f"Total chunks: {summary['total']}")
    console.print(f"Successful: {summary['successful']}")
    console.print(f"Failed: {summary['failed']}")
    console.print(f"Previously cached: {summary['cached']}")
    console.print(f"Newly successful: {newly_successful}")
    console.print(f"Newly failed: {newly_failed}")

    console.print(
        f"\nResults saved to: {output_path}"
    )

    return summary


# ==================================================
# 12. DIRECT EXECUTION
# ==================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract graph evidence from a chunk file.")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--cache", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--group-size", type=int, default=1, choices=range(1, MAX_GROUP_SIZE + 1), help="Independent chunks per synchronous model request")
    args = parser.parse_args()
    run_bulk_extraction(
        max_workers=args.workers,
        max_attempts=args.attempts,
        chunks_path=args.chunks,
        output_path=args.cache,
        group_size=args.group_size,
    )
