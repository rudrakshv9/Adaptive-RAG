"""Generate source-grounded answers from hybrid retrieval evidence."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from langchain_core.documents import Document

from .hybrid import HybridRetriever
from .reranker import content_terms

MAX_GENERATION_ATTEMPTS = 4
GENERATION_REQUEST_INTERVAL_SECONDS = 4.5
_generation_request_lock = threading.Lock()
_next_generation_request_time = 0.0
_answer_cache_lock = threading.Lock()
ANSWER_CACHE_VERSION = 1
ANSWER_PROMPT_VERSION = 5
MAX_ANSWER_CACHE_ENTRIES = 500
ANSWER_CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "answer_cache.json"


class GenerationRequestError(RuntimeError):
    """Generation failure with request and waiting time details."""

    def __init__(self, message: str, timings: dict):
        super().__init__(message)
        self.timings = dict(timings)


class _JSONAnswerStreamer:
    """Decode and emit the answer string from a streamed JSON response."""

    def __init__(self, callback):
        self.callback = callback
        self.buffer = ""
        self.sent_text = ""

    def feed(self, text: str) -> None:
        self.buffer += text
        match = re.search(r'"answer"\s*:\s*"', self.buffer)
        if not match:
            return

        start = match.end()
        cursor = start
        end = len(self.buffer)
        while cursor < len(self.buffer):
            char = self.buffer[cursor]
            if char == "\\":
                if cursor + 1 >= len(self.buffer):
                    end = cursor
                    break
                if self.buffer[cursor + 1] == "u":
                    if cursor + 6 > len(self.buffer):
                        end = cursor
                        break
                    cursor += 6
                    continue
                cursor += 2
                continue
            if char == '"':
                end = cursor
                break
            cursor += 1

        try:
            decoded = json.loads('"' + self.buffer[start:end] + '"')
        except json.JSONDecodeError:
            return
        if decoded.startswith(self.sent_text):
            delta = decoded[len(self.sent_text):]
            if delta:
                self.callback(delta)
                self.sent_text = decoded


def _compress_context_text(question: str, text: str, max_sentences: int = 4) -> str:
    """Keep query-matched sentences plus nearby context from lower-ranked chunks."""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if part.strip()]
    if len(sentences) <= max_sentences:
        return text

    question_terms = content_terms(question)
    if not question_terms:
        return text
    scores = [len(question_terms & content_terms(sentence)) for sentence in sentences]
    ranked = sorted(
        (index for index, score in enumerate(scores) if score > 0),
        key=lambda index: (-scores[index], index),
    )
    if not ranked:
        return text

    selected = set(ranked[:2])
    for index in list(ranked[:2]):
        for neighbor in (index - 1, index + 1):
            if 0 <= neighbor < len(sentences) and len(selected) < max_sentences:
                selected.add(neighbor)
    for index in ranked[2:]:
        if len(selected) >= max_sentences:
            break
        selected.add(index)
    return " ".join(sentences[index] for index in sorted(selected))


_ABSTENTION_PATTERNS = (
    re.compile(r"\b(?:does not|doesn't|did not|didn't) (?:provide|specify|state|contain|report|mention|include|give|list)\b", re.I),
    re.compile(r"\bnot (?:provided|specified|stated|available|reported|mentioned)\b", re.I),
    re.compile(r"\b(?:cannot|can't|could not|couldn't) (?:determine|find|answer)\b", re.I),
    re.compile(r"\binsufficient (?:information|evidence)\b", re.I),
    re.compile(r"\b(?:information|evidence) (?:is|was|appears) insufficient\b", re.I),
    re.compile(r"\b(?:evidence|information|facts?)(?:\s+\w+){0,4}\s+(?:is|are|was|were)\s+insufficient\b", re.I),
    re.compile(r"\binsufficient\b.{0,60}\bto\s+(?:state|provide|determine|find|answer|report)\b", re.I),
    re.compile(r"\b(?:unable to|no way to) (?:determine|find|answer)\b", re.I),
    re.compile(r"\bthe document (?:doesn't|does not) mention\b", re.I),
    re.compile(
        r"\bno (?:exact )?(?:cost|price|amount|time|value|figure|data|information)\b"
        r".{0,80}\b(?:provided|specified|stated|given|reported|mentioned|available|found)\b",
        re.I,
    ),
    re.compile(
        r"\bno\b.{0,40}\b(?:cost|price|amount|time|value|figure|data|information)\b"
        r".{0,80}\b(?:provided|specified|stated|given|reported|mentioned|available|found|included|listed)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:cost|price|amount|time|value|figure|data|information)\b.{0,80}"
        r"\b(?:is|was|are|were)?\s*(?:not|never|isn't|wasn't)\s*"
        r"(?:provided|specified|stated|given|reported|mentioned|available|found|included|listed)\b",
        re.I,
    ),
)


def _is_explicit_abstention(answer: str) -> bool:
    return any(pattern.search(answer) for pattern in _ABSTENTION_PATTERNS)


def _comparison_retry_is_grounded(
    generated: dict,
    labels: dict,
    required_sources: set[str],
) -> bool:
    """Accept a comparison retry only when its citations cover both sources."""
    answer = generated.get("answer")
    if not isinstance(answer, str) or not answer.strip() or _is_explicit_abstention(answer):
        return False

    cited_labels = []
    marker_pattern = re.compile(r"\[(C\d+(?:\s*,\s*C\d+)*)\]")
    for match in marker_pattern.finditer(answer):
        cited_labels.extend(re.findall(r"C\d+", match.group(1)))

    cited_sources = {
        labels[label]["source"]
        for label in cited_labels
        if isinstance(label, str) and label in labels
    }
    return required_sources.issubset(cited_sources)


def _merge_generation_timings(first: dict, second: dict) -> dict:
    """Combine timing counters for an initial request and semantic retry."""
    merged = dict(first)
    for key in (
        "generation_seconds",
        "model_request_seconds",
        "request_pacing_seconds",
        "retry_wait_seconds",
        "generation_attempts",
    ):
        merged[key] = first.get(key, 0.0) + second.get(key, 0.0)
    merged["semantic_retry_attempts"] = 1
    return merged


def _wait_for_generation_slot() -> float:
    global _next_generation_request_time
    with _generation_request_lock:
        wait_time = _next_generation_request_time - time.monotonic()
        if wait_time > 0:
            time.sleep(wait_time)
        _next_generation_request_time = (
            time.monotonic() + GENERATION_REQUEST_INTERVAL_SECONDS
        )
        return max(wait_time, 0.0)


def _generation_backoff(attempt: int) -> int:
    return min(5 * (2 ** (attempt - 1)), 60)


def _rate_limit_retry_delay(error: Exception) -> int:
    error_text = str(error)
    for pattern in (
        r"retry in\s+(\d+(?:\.\d+)?)\s*s",
        r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s",
    ):
        match = re.search(pattern, error_text, re.IGNORECASE)
        if match:
            return int(float(match.group(1)) + 0.999999) + 2
    return 60


def _generate_with_retries(client, model: str, prompt: str, config, stream_callback=None):
    from google.genai import errors
    from types import SimpleNamespace

    retryable_server_errors = {500, 502, 503, 504}
    timing = {
        "generation_attempts": 0,
        "model_request_seconds": 0.0,
        "request_pacing_seconds": 0.0,
        "retry_wait_seconds": 0.0,
    }
    generation_started = time.perf_counter()

    def fail(error):
        timing["generation_seconds"] = time.perf_counter() - generation_started
        raise GenerationRequestError(str(error), timing) from error

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        streamer = _JSONAnswerStreamer(stream_callback) if stream_callback else None
        try:
            timing["request_pacing_seconds"] += _wait_for_generation_slot()
            timing["generation_attempts"] += 1
            request_started = time.perf_counter()
            if streamer:
                response_parts = []
                for chunk in client.models.generate_content_stream(
                    model=model,
                    contents=prompt,
                    config=config,
                ):
                    text = getattr(chunk, "text", None)
                    if text:
                        response_parts.append(text)
                        streamer.feed(text)
                response = SimpleNamespace(text="".join(response_parts))
            else:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
            timing["model_request_seconds"] += time.perf_counter() - request_started
            timing["generation_seconds"] = time.perf_counter() - generation_started
            return response, timing, streamer.sent_text if streamer else ""
        except errors.APIError as error:
            timing["model_request_seconds"] += time.perf_counter() - request_started
            code = getattr(error, "code", None)
            error_text = str(error).lower()
            if code in retryable_server_errors:
                delay = _generation_backoff(attempt)
            elif code == 429 and any(
                marker in error_text
                for marker in ("per minute", "retrydelay", "please retry in")
            ):
                delay = _rate_limit_retry_delay(error)
            else:
                fail(error)
            if attempt == MAX_GENERATION_ATTEMPTS or (streamer and streamer.sent_text):
                fail(error)
            print(
                f"Gemini API error ({code}). Retrying in {delay} seconds "
                f"(attempt {attempt + 1}/{MAX_GENERATION_ATTEMPTS})..."
            )
            timing["retry_wait_seconds"] += delay
            time.sleep(delay)
        except (TimeoutError, ConnectionError) as error:
            timing["model_request_seconds"] += time.perf_counter() - request_started
            if attempt == MAX_GENERATION_ATTEMPTS or (streamer and streamer.sent_text):
                fail(error)
            delay = _generation_backoff(attempt)
            print(
                f"Gemini connection error. Retrying in {delay} seconds "
                f"(attempt {attempt + 1}/{MAX_GENERATION_ATTEMPTS})..."
            )
            timing["retry_wait_seconds"] += delay
            time.sleep(delay)


def _answer_cache_key(prompt: str, model: str) -> str:
    payload = json.dumps(
        {
            "cache_version": ANSWER_CACHE_VERSION,
            "prompt_version": ANSWER_PROMPT_VERSION,
            "model": model,
            "generation_config": {
                "response_mime_type": "application/json",
                "max_output_tokens": 400,
                "temperature": 0,
                "thinking_level": "MINIMAL",
            },
            "prompt": prompt,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_cached_answer(cache_key: str) -> dict | None:
    with _answer_cache_lock:
        try:
            cache = json.loads(ANSWER_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (
            not isinstance(cache, dict)
            or cache.get("version") != ANSWER_CACHE_VERSION
            or not isinstance(cache.get("entries"), dict)
        ):
            return None
        entry = cache.get("entries", {}).get(cache_key)
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("answer"), str)
            and isinstance(entry.get("citations"), list)
        ):
            return entry
        return None


def _write_cached_answer(cache_key: str, result: dict) -> None:
    with _answer_cache_lock:
        try:
            cache = json.loads(ANSWER_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cache = {"version": ANSWER_CACHE_VERSION, "entries": {}}
        if (
            not isinstance(cache, dict)
            or cache.get("version") != ANSWER_CACHE_VERSION
            or not isinstance(cache.get("entries"), dict)
        ):
            cache = {"version": ANSWER_CACHE_VERSION, "entries": {}}
        cache.setdefault("entries", {})[cache_key] = result
        while len(cache["entries"]) > MAX_ANSWER_CACHE_ENTRIES:
            cache["entries"].pop(next(iter(cache["entries"])))

        temporary_path = None
        try:
            ANSWER_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=ANSWER_CACHE_PATH.parent,
                prefix=".answer-cache-",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(cache, temporary_file, indent=2, ensure_ascii=False)
                temporary_file.write("\n")
            os.replace(temporary_path, ANSWER_CACHE_PATH)
        except OSError:
            if temporary_path and temporary_path.exists():
                temporary_path.unlink(missing_ok=True)
def _citation_label(index: int) -> str:
    return f"C{index}"

_RELATION_VERBS = {
    "CONTROLS": "controls",
    "POSITIONS": "positions",
}
_RELATION_PRIORITY = {"CONTROLS": 2, "POSITIONS": 1}


def _supplement_missing_graph_facts(
    answer: str,
    relationships: list[dict],
    labels: dict[str, dict],
) -> tuple[str, list[str]]:
    """Append query-matched control/position facts omitted by the model."""
    folded_answer = answer.casefold()
    best_facts = {}
    for relationship in relationships:
        relation = str(relationship.get("relation", "")).upper()
        verb = _RELATION_VERBS.get(relation)
        source = relationship.get("source")
        target = relationship.get("target")
        if not verb or not isinstance(source, str) or not isinstance(target, str):
            continue
        if source.casefold() in folded_answer and target.casefold() in folded_answer:
            continue
        evidence_labels = [
            label
            for evidence in relationship.get("evidence", [])
            for label, metadata in labels.items()
            if metadata.get("chunk_id") == evidence.get("chunk_id")
        ]
        if not evidence_labels:
            continue
        key = (source.casefold(), target.casefold())
        previous = best_facts.get(key)
        fact = {
            "source": source,
            "target": target,
            "verb": verb,
            "priority": _RELATION_PRIORITY[relation],
            "citations": list(dict.fromkeys(evidence_labels)),
        }
        if previous is None or fact["priority"] > previous["priority"]:
            best_facts[key] = fact
        elif fact["priority"] == previous["priority"]:
            previous["citations"] = list(dict.fromkeys(previous["citations"] + fact["citations"]))

    grouped = {}
    for fact in best_facts.values():
        key = (fact["source"], fact["verb"])
        group = grouped.setdefault(key, {"targets": [], "citations": []})
        if fact["target"] not in group["targets"]:
            group["targets"].append(fact["target"])
        group["citations"] = list(dict.fromkeys(group["citations"] + fact["citations"]))

    additions = []
    used_citations = []
    for (source, verb), group in grouped.items():
        targets = group["targets"]
        if len(targets) == 1:
            target_text = targets[0]
        else:
            target_text = ", ".join(targets[:-1]) + " and " + targets[-1]
        citation_text = ", ".join(f"[{label}]" for label in group["citations"])
        additions.append(f"The graph also records that {source} {verb} {target_text} {citation_text}.")
        used_citations.extend(group["citations"])

    if additions:
        answer = answer.rstrip() + " " + " ".join(additions)
    return answer, list(dict.fromkeys(used_citations))


def answer_question(
    question: str,
    *,
    model: str | None = None,
    context_top_k: int = 8,
    client=None,
    retriever: HybridRetriever | None = None,
    retrieval_result: dict | None = None,
    stream_callback=None,
    use_cache: bool = True,
) -> dict:
    """Retrieve evidence, ask Gemini for a cited answer, and validate citations."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if context_top_k < 1:
        raise ValueError("context_top_k must be positive.")

    if client is None:
        from dotenv import load_dotenv
        from google import genai

        load_dotenv()
        client = genai.Client()
    else:
        from dotenv import load_dotenv

        load_dotenv()

    from google.genai import types

    model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    if retriever is None:
        retriever = HybridRetriever(client=client)

    if retrieval_result is None:
        retrieval_started = time.perf_counter()
        retrieval = retriever.retrieve(
            question.strip(),
            graph_top_k=5,
            final_top_k=max(context_top_k, 5),
        )
        retrieval_seconds = time.perf_counter() - retrieval_started
    else:
        retrieval = retrieval_result
        retrieval_seconds = 0.0
    selected = []
    seen = set()
    retrieval_rank = {
        chunk["chunk_id"]: rank
        for rank, chunk in enumerate(retrieval.get("chunks", []))
    }
    source_balanced_chunk_ids = set(retrieval.get("source_balanced_chunk_ids", []))
    for chunk in retrieval["chunks"][:context_top_k]:
        chunk_id = chunk["chunk_id"]
        if chunk_id not in seen:
            selected.append(retriever.chunk_by_id[chunk_id])
            seen.add(chunk_id)

    # Include source chunks that support selected graph facts, even if they fell
    # just outside the vector top-k, so every graph claim remains citable.
    for relationship in retrieval.get("relationships", []):
        for evidence in relationship.get("evidence", []):
            chunk_id = evidence.get("chunk_id")
            if chunk_id in retriever.chunk_by_id and chunk_id not in seen:
                selected.append(retriever.chunk_by_id[chunk_id])
                seen.add(chunk_id)

    if not selected:
        answer = "I could not find supporting passages in the indexed document."
        if stream_callback:
            stream_callback(answer)
        return {
            "question": question.strip(),
            "answer": answer,
            "citations": [],
            "timings": {
                "retrieval_seconds": retrieval_seconds,
                "generation_seconds": 0.0,
                "model_request_seconds": 0.0,
                "request_pacing_seconds": 0.0,
                "retry_wait_seconds": 0.0,
                "generation_attempts": 0,
                "cache_hit": False,
                "context_chunk_count": 0,
                "original_context_chars": 0,
                "supplied_context_chars": 0,
                "context_compression_ratio": 0.0,
            },
        }

    labels = {}
    context_chunks = []
    original_context_chars = 0
    supplied_context_chars = 0
    for index, chunk in enumerate(selected, start=1):
        label = _citation_label(index)

        source_text = chunk.get("text", "")
        original_context_chars += len(source_text)

        rank = retrieval_rank.get(chunk["chunk_id"])
        context_text = (
            source_text
            if (rank is not None and rank < 2)
            or chunk["chunk_id"] in source_balanced_chunk_ids
            else _compress_context_text(question, source_text)
        )

        supplied_context_chars += len(context_text)

        # Represent retrieved evidence using LangChain's Document abstraction.
        evidence_document = Document(
            page_content=context_text,
            metadata={
                "label": label,
                "source": chunk.get("source"),
                "page": chunk.get("page"),
                "chunk_id": chunk.get("chunk_id"),
            },
        )

        labels[label] = {
            "source": evidence_document.metadata["source"],
            "page": evidence_document.metadata["page"],
            "chunk_id": evidence_document.metadata["chunk_id"],
        }

        context_chunks.append(
            f"[{evidence_document.metadata['label']}] "
            f"source={evidence_document.metadata['source']}; "
            f"page={evidence_document.metadata['page']}; "
            f"chunk_id={evidence_document.metadata['chunk_id']}\n"
            f"{evidence_document.page_content}"
        )

    required_comparison_sources = {
        labels[label]["source"]
        for label in labels
        if labels[label]["chunk_id"] in source_balanced_chunk_ids
    }
    eligible_for_comparison_retry = len(required_comparison_sources) >= 2

    context_stats = {
        "context_chunk_count": len(selected),
        "original_context_chars": original_context_chars,
        "supplied_context_chars": supplied_context_chars,
        "context_compression_ratio": (
            1.0 - supplied_context_chars / original_context_chars
            if original_context_chars else 0.0
        ),
    }

    graph_facts = []
    for relationship in retrieval.get("relationships", []):
        source_citations = []
        for evidence in relationship.get("evidence", []):
            label = next(
                (key for key, value in labels.items() if value["chunk_id"] == evidence.get("chunk_id")),
                None,
            )
            if label:
                source_citations.append(label)
        if source_citations:
            description = "; ".join(relationship.get("descriptions", []))
            graph_facts.append(
                f"[{', '.join(source_citations)}] "
                f"{relationship.get('source')} --{relationship.get('relation')}--> "
                f"{relationship.get('target')}: {description}"
            )

    prompt = f"""Answer the question using only the supplied document evidence and graph facts.

Rules:
- Do not use outside knowledge or infer facts not supported by the evidence.
- Answer the full scope of the question, not only the first supporting fact.
- For questions comparing multiple documents, state the relevant evidence from each document separately before drawing a comparison. Do not abstain only because the supporting facts come from different documents when both are present.
- For questions asking "which" items or components, use a concise list with one entry for each distinct item in the evidence that directly answers the question.
- State each item's role once; do not repeat the same fact in a second sentence.
- Include relevant graph facts when they add a distinct, supported relationship, and distinguish a control system from the components it controls.
- If evidence is insufficient, say exactly: "The supplied evidence is insufficient to answer this question." Return an empty citations list.
- Cite every factual claim inline using one or more evidence labels, for example [C1] or [C1, C2].
- In the answer text, use only evidence labels; do not expand them into source/page strings.
- Only cite labels that appear in the supplied context.
- Match the exact scope and property asked in the question. Do not substitute
  a related component, measurement, condition, or specification for the
  requested system-level fact.
- A value stated for an individual component must not be presented as a
  value for the entire system unless the evidence explicitly establishes
  that relationship.
- For questions asking for a maximum, minimum, limit, or range, verify that
  the evidence explicitly describes that same limit or range for the
  requested subject.
- If the evidence provides only a related but non-equivalent value, treat
  the answer as insufficient and use the exact abstention response.
- Return only valid JSON with this exact shape:
  {{"answer": "...", "citations": ["C1", "C2"]}}

Question:
{question.strip()}

Document evidence:
{chr(10).join(context_chunks)}

Graph facts:
{chr(10).join(graph_facts) if graph_facts else "No matching graph relationships were retrieved."}
"""
    if eligible_for_comparison_retry:
        prompt += (
            "\n\nThis is a source-balanced multi-document comparison. Evidence was "
            "selected from these sources: "
            f"{', '.join(sorted(required_comparison_sources))}. When it supports both "
            "parts, answer each source's part separately and cite each source."
        )

    cache_key = _answer_cache_key(prompt, model)
    if use_cache:
        cached = _read_cached_answer(cache_key)
        if cached:
            if stream_callback:
                stream_callback(cached["answer"])
            return {
                "question": question.strip(),
                "answer": cached["answer"],
                "citations": cached["citations"],
                "model": cached.get("model", model),
                "timings": {
                    "retrieval_seconds": retrieval_seconds,
                    "generation_seconds": 0.0,
                    "model_request_seconds": 0.0,
                    "request_pacing_seconds": 0.0,
                    "retry_wait_seconds": 0.0,
                    "generation_attempts": 0,
                    "cache_hit": True,
                    **context_stats,
                },
            }

    generation_stream_callback = (
        None if eligible_for_comparison_retry else stream_callback
    )
    try:
        response, generation_timing, streamed_answer = _generate_with_retries(
            client=client,
            model=model,
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                max_output_tokens=400,
                temperature=0,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            ),
            stream_callback=generation_stream_callback,
        )
    except GenerationRequestError as error:
        error.timings.update(context_stats)
        raise
    if not response.text:
        raise ValueError("Gemini returned an empty answer.")
    generated = json.loads(response.text)
    if not isinstance(generated, dict) or not isinstance(generated.get("answer"), str):
        raise ValueError("Gemini answer must be a JSON object with an answer string.")

    semantic_retry_error = None
    if eligible_for_comparison_retry and _is_explicit_abstention(generated["answer"]):
        retry_prompt = (
            f"{prompt}\n\n"
            "A previous generation abstained. Re-check the supplied evidence before "
            "deciding. The question is answerable only if both source-specific parts "
            "are directly supported. If both are supported, give one concise, cited "
            "statement for each source; do not abstain just because the evidence comes "
            "from different documents. If either part is missing, keep the exact "
            "insufficient-evidence abstention. Return the required JSON object."
        )
        try:
            retry_response, retry_timing, _ = _generate_with_retries(
                client=client,
                model=model,
                prompt=retry_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    max_output_tokens=400,
                    temperature=0,
                    thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
                ),
            )
            generation_timing = _merge_generation_timings(
                generation_timing,
                retry_timing,
            )
            retry_generated = json.loads(retry_response.text or "")
            if (
                isinstance(retry_generated, dict)
                and _comparison_retry_is_grounded(
                    retry_generated,
                    labels,
                    required_comparison_sources,
                )
            ):
                generated = retry_generated
                streamed_answer = ""
        except (GenerationRequestError, json.JSONDecodeError, TypeError) as error:
            retry_timing = getattr(error, "timings", {})
            if retry_timing:
                generation_timing = _merge_generation_timings(
                    generation_timing,
                    retry_timing,
                )
            semantic_retry_error = str(error)

    answer = generated["answer"].strip()
    answer, graph_citations = _supplement_missing_graph_facts(
        answer,
        retrieval.get("relationships", []),
        labels,
    )
    requested_citations = generated.get("citations", [])
    if not isinstance(requested_citations, list):
        requested_citations = []
    marker_citations = []
    marker_pattern = re.compile(r"\[(C\d+(?:\s*,\s*C\d+)*)\]")
    for match in marker_pattern.finditer(answer):
        marker_citations.extend(re.findall(r"C\d+", match.group(1)))
    valid_ids = list(dict.fromkeys(
        citation for citation in [*requested_citations, *marker_citations, *graph_citations]
        if isinstance(citation, str) and citation in labels
    ))
    if answer and selected and not valid_ids and not _is_explicit_abstention(answer):
        raise ValueError("Gemini returned an answer without a valid evidence citation.")
    missing_inline_ids = [citation for citation in valid_ids if citation not in marker_citations]
    if answer and missing_inline_ids:
        answer = answer.rstrip() + f" [{', '.join(missing_inline_ids)}]"

    if stream_callback:
        if streamed_answer and answer.startswith(streamed_answer):
            remaining = answer[len(streamed_answer):]
            if remaining:
                stream_callback(remaining)
        elif not streamed_answer:
            stream_callback(answer)

    citation_records = [
        {"label": citation, **labels[citation]}
        for citation in valid_ids
    ]

    def render_marker(match):
        citation_ids = re.findall(r"C\d+", match.group(1))
        rendered = [
            f"{labels[citation]['source']}, p. {labels[citation]['page']}, "
            f"{labels[citation]['chunk_id']}"
            for citation in citation_ids
            if citation in labels
        ]
        return "[" + "; ".join(rendered) + "]" if rendered else ""

    answer = marker_pattern.sub(render_marker, answer)
    if use_cache:
        _write_cached_answer(cache_key, {
            "answer": answer,
            "citations": citation_records,
            "model": model,
        })
    timings = {
        "retrieval_seconds": retrieval_seconds,
        **generation_timing,
        "cache_hit": False,
        **context_stats,
    }
    if semantic_retry_error:
        timings["semantic_retry_error"] = semantic_retry_error
    return {
        "question": question.strip(),
        "answer": answer,
        "citations": citation_records,
        "model": model,
        "timings": timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer a question using vector and graph evidence."
    )
    parser.add_argument("question", help="Question about the indexed documents")
    parser.add_argument("--context-top-k", type=int, default=8)
    parser.add_argument("--no-cache", action="store_true", help="Force a fresh Gemini answer")
    args = parser.parse_args()

    def display_delta(text: str) -> None:
        print(text, end="", flush=True)

    try:
        result = answer_question(
            args.question,
            context_top_k=args.context_top_k,
            stream_callback=display_delta,
            use_cache=not args.no_cache,
        )
    except Exception:
        print()
        raise
    print()
    if result["citations"]:
        print("\nSources:")
        for index, citation in enumerate(result["citations"], start=1):
            label = citation.get("label", f"C{index}")
            print(
                f"- {label}: {citation['source']}, page {citation['page']}, "
                f"chunk {citation['chunk_id']}"
            )
    timings = result["timings"]
    print(
        "\nTiming: retrieval/embedding "
        f"{timings.get('retrieval_seconds', 0.0):.2f}s; generation wall "
        f"{timings.get('generation_seconds', 0.0):.2f}s; model request "
        f"{timings.get('model_request_seconds', 0.0):.2f}s; pacing "
        f"{timings.get('request_pacing_seconds', 0.0):.2f}s; retry wait "
        f"{timings.get('retry_wait_seconds', 0.0):.2f}s; attempts "
        f"{timings.get('generation_attempts', 0)}; cache hit "
        f"{timings.get('cache_hit', False)}; context supplied "
        f"{timings.get('supplied_context_chars', 0)} chars "
        f"({timings.get('context_compression_ratio', 0.0):.0%} reduced)"
    )


if __name__ == "__main__":
    main()

