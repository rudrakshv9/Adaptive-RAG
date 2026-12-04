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
from .router import (
    INTENT_GENERAL,
    INTENT_MIXED,
    INTENT_WORKSPACE_RAG,
    QueryIntentDecision,
    WorkspaceProfile,
    build_workspace_profile,
    classify_query_intent,
)

MAX_GENERATION_ATTEMPTS = 4
GENERATION_REQUEST_INTERVAL_SECONDS = 4.5
_generation_request_lock = threading.Lock()
_next_generation_request_time = 0.0
_answer_cache_lock = threading.Lock()
ANSWER_CACHE_VERSION = 1
ANSWER_PROMPT_VERSION = 6
CONVERSATION_HISTORY_LIMIT = 6
MAX_ANSWER_CACHE_ENTRIES = 500
ANSWER_CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "answer_cache.json"


class GenerationRequestError(RuntimeError):
    """Generation failure with request and waiting time details."""

    def __init__(self, message: str, timings: dict):
        super().__init__(message)
        self.timings = dict(timings)


class _JSONAnswerStreamer:
    """Decode and emit the answer string from a streamed JSON response."""

    _MARKER_RE = re.compile(r"\[(C\d+(?:\s*[,;]\s*C\d+)*)\]")
    _MARKER_PREFIX_RE = re.compile(
        r"\[(?:C(?:\d+(?:\s*[,;]\s*(?:C\d*)?)?)?)?$"
    )

    def __init__(self, callback, marker_renderer=None):
        self.callback = callback
        self.marker_renderer = marker_renderer
        self.buffer = ""
        self.decoded_cursor = 0
        self.sent_text = ""

    def _emit(self, text: str) -> None:
        if not text:
            return
        if not self.sent_text:
            text = text.lstrip()
        if text:
            self.callback(text)
            self.sent_text += text

    def _drain(self, decoded: str, *, final: bool = False) -> None:
        pending = decoded[self.decoded_cursor:]
        if not pending:
            return

        if not self.sent_text:
            stripped = pending.lstrip()
            self.decoded_cursor += len(pending) - len(stripped)
            pending = stripped
            if not pending:
                return

        if not final:
            trailing_len = len(pending) - len(pending.rstrip())
            safe_limit = len(pending) - trailing_len
        else:
            safe_limit = len(pending)

        index = 0
        while index < safe_limit:
            if self.marker_renderer is not None and pending[index] == "[":
                close_index = pending.find("]", index)
                if close_index != -1:
                    candidate = pending[index:close_index + 1]
                    if self._MARKER_RE.fullmatch(candidate):
                        self._emit(self.marker_renderer(candidate))
                        index = close_index + 1
                        continue
                else:
                    remainder = pending[index:]
                    if not final and self._MARKER_PREFIX_RE.fullmatch(remainder):
                        break

            next_bracket = pending.find("[", index + 1) if self.marker_renderer is not None else -1
            if next_bracket == -1 or next_bracket > safe_limit:
                chunk = pending[index:safe_limit]
                self._emit(chunk)
                index = safe_limit
            else:
                chunk = pending[index:next_bracket]
                self._emit(chunk)
                index = next_bracket

        self.decoded_cursor += index

    def feed(self, text: str) -> None:
        self.buffer += text
        match = re.search(r'"answer"\s*:\s*"', self.buffer)
        if not match:
            return

        start = match.end()
        cursor = start
        end = len(self.buffer)
        string_closed = False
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
                string_closed = True
                break
            cursor += 1

        try:
            decoded = json.loads('"' + self.buffer[start:end] + '"')
        except json.JSONDecodeError:
            return
        self._drain(decoded, final=string_closed)

    def flush(self) -> None:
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
        self._drain(decoded.rstrip(), final=True)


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
    marker_pattern = re.compile(r"\[(C\d+(?:\s*[,;]\s*C\d+)*)\]")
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


def _generate_with_retries(
    client,
    model: str,
    prompt: str,
    config,
    stream_callback=None,
    marker_renderer=None,
    *,
    plain_text: bool = False,
):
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

    can_stream = bool(stream_callback and callable(getattr(client.models, "generate_content_stream", None)))

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):
        streamer = (
            None
            if (plain_text or not can_stream)
            else _JSONAnswerStreamer(stream_callback, marker_renderer=marker_renderer)
        )
        sent_plain_text = ""
        try:
            timing["request_pacing_seconds"] += _wait_for_generation_slot()
            timing["generation_attempts"] += 1
            request_started = time.perf_counter()
            if can_stream and plain_text:
                response_parts = []
                for chunk in client.models.generate_content_stream(
                    model=model,
                    contents=prompt,
                    config=config,
                ):
                    text = getattr(chunk, "text", None)
                    if text:
                        response_parts.append(text)
                        sent_plain_text += text
                        stream_callback(text)
                response = SimpleNamespace(text="".join(response_parts))
            elif streamer:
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
                streamer.flush()
                response = SimpleNamespace(text="".join(response_parts))
            else:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
            timing["model_request_seconds"] += time.perf_counter() - request_started
            timing["generation_seconds"] = time.perf_counter() - generation_started
            sent_so_far = sent_plain_text if plain_text else (streamer.sent_text if streamer else "")
            return response, timing, sent_so_far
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
            if attempt == MAX_GENERATION_ATTEMPTS or sent_plain_text or (streamer and streamer.sent_text):
                fail(error)
            print(
                f"Gemini API error ({code}). Retrying in {delay} seconds "
                f"(attempt {attempt + 1}/{MAX_GENERATION_ATTEMPTS})..."
            )
            timing["retry_wait_seconds"] += delay
            time.sleep(delay)
        except (TimeoutError, ConnectionError) as error:
            timing["model_request_seconds"] += time.perf_counter() - request_started
            if attempt == MAX_GENERATION_ATTEMPTS or sent_plain_text or (streamer and streamer.sent_text):
                fail(error)
            delay = _generation_backoff(attempt)
            print(
                f"Gemini connection error. Retrying in {delay} seconds "
                f"(attempt {attempt + 1}/{MAX_GENERATION_ATTEMPTS})..."
            )
            timing["retry_wait_seconds"] += delay
            time.sleep(delay)


def _resolve_answer_cache_path(
    cache_path: Path | None,
    retriever=None,
) -> Path:
    if cache_path is not None:
        return Path(cache_path)
    chunks_path = getattr(retriever, "chunks_path", None)
    if chunks_path is not None:
        return Path(chunks_path).resolve().parent / "answer_cache.json"
    return ANSWER_CACHE_PATH


def _resolve_corpus_cache_id(cache_path: Path, retriever=None) -> str:
    chunks_path = getattr(retriever, "chunks_path", None)
    if chunks_path is not None:
        return str(Path(chunks_path).resolve())
    return str(Path(cache_path).resolve())


def _answer_cache_key(
    prompt: str,
    model: str,
    corpus_id: str | None = None,
    *,
    route_mode: str | None = None,
) -> str:
    payload_data = {
        "cache_version": ANSWER_CACHE_VERSION,
        "prompt_version": ANSWER_PROMPT_VERSION,
        "model": model,
        "generation_config": {
            "response_mime_type": "text/plain" if route_mode == INTENT_GENERAL else "application/json",
            "max_output_tokens": 400,
            "temperature": 0,
            "thinking_level": "MINIMAL",
        },
        "prompt": prompt,
    }
    if route_mode and route_mode != INTENT_WORKSPACE_RAG:
        payload_data["route_mode"] = route_mode
    if corpus_id is not None:
        payload_data["corpus_id"] = corpus_id
    payload = json.dumps(
        payload_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_cached_answer(
    cache_key: str,
    cache_path: Path = ANSWER_CACHE_PATH,
) -> dict | None:
    cache_path = Path(cache_path)
    with _answer_cache_lock:
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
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


def _write_cached_answer(
    cache_key: str,
    result: dict,
    cache_path: Path = ANSWER_CACHE_PATH,
) -> None:
    cache_path = Path(cache_path)
    with _answer_cache_lock:
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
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
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=cache_path.parent,
                prefix=".answer-cache-",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(cache, temporary_file, indent=2, ensure_ascii=False)
                temporary_file.write("\n")
            os.replace(temporary_path, cache_path)
        except OSError:
            if temporary_path and temporary_path.exists():
                temporary_path.unlink(missing_ok=True)
def _citation_label(index: int) -> str:
    return f"C{index}"


def _extract_citation_metadata(
    citations: list[dict] | None = None,
    retrieval_chunks: list[dict] | None = None,
) -> tuple[
    list[tuple[str, str, str]],
    dict[str, str],
    set[str],
    set[str],
    set[str],
]:
    pairs: list[tuple[str, str, str]] = []
    label_map: dict[str, str] = {}
    known_chunk_ids: set[str] = set()
    known_labels: set[str] = set()
    known_citation_texts: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    for item in [*(citations or []), *(retrieval_chunks or [])]:
        if not isinstance(item, dict):
            continue
        source = item.get("source")
        page = item.get("page")
        chunk_id = item.get("chunk_id")
        label = item.get("label")
        if isinstance(label, str) and label:
            known_labels.add(label)
        if chunk_id:
            known_chunk_ids.add(str(chunk_id))
        if source is not None and page is not None:
            short = f"{source}, p. {page}"
            known_citation_texts.add(short.casefold())
            known_citation_texts.add(f"{source}, pp. {page}".casefold())
            known_citation_texts.add(f"{source}, page {page}".casefold())
            if isinstance(label, str) and label and label not in label_map:
                label_map[label] = short
            if chunk_id:
                full = f"{short}, {chunk_id}"
                known_citation_texts.add(full.casefold())
                if (full, str(chunk_id)) not in seen_pairs:
                    seen_pairs.add((full, str(chunk_id)))
                    pairs.append((full, short, str(chunk_id)))
    return pairs, label_map, known_chunk_ids, known_labels, known_citation_texts


def _strip_chunk_ids_from_answer(
    answer_text: str,
    citations: list[dict] | None = None,
    *,
    retrieval_chunks: list[dict] | None = None,
) -> str:
    """Strip internal chunk IDs and raw citation labels while keeping source/page citations."""
    if not answer_text or (not citations and not retrieval_chunks):
        return answer_text

    pairs, label_map, _, _, _ = _extract_citation_metadata(citations, retrieval_chunks)
    if not pairs and not label_map:
        return answer_text

    marker_only_re = re.compile(r"^C\d+(?:\s*[,;]\s*C\d+)*$")

    def _clean_bracket(match: re.Match[str]) -> str:
        inner = match.group(1)
        stripped_inner = inner.strip()
        if marker_only_re.fullmatch(stripped_inner) and label_map:
            cids = re.findall(r"C\d+", stripped_inner)
            expanded = [label_map[c] for c in cids if c in label_map]
            if expanded:
                return "[" + "; ".join(dict.fromkeys(expanded)) + "]"
            return match.group(0)

        updated = inner
        matched = False
        for full, short, chunk_id in pairs:
            if full in updated:
                updated = updated.replace(full, short)
                matched = True
            elif chunk_id in updated and short in updated:
                updated = re.sub(
                    rf"\s*,\s*{re.escape(chunk_id)}\b",
                    "",
                    updated,
                )
                matched = True
        if not matched:
            return match.group(0)
        parts = [part.strip() for part in updated.split(";") if part.strip()]
        deduped = list(dict.fromkeys(parts))
        return "[" + "; ".join(deduped) + "]"

    return re.sub(r"\[([^\[\]]+)\]", _clean_bracket, answer_text)


_LABEL_LIST_RE = re.compile(r"^C\d+(?:\s*,\s*C\d+)*$")
_SINGLE_SOURCE_PAGE_PATTERN = (
    r"[^\[\];]+?,\s*(?:p\.|pp\.|page)\s*(?:\d+(?:\s*[-–,]\s*\d+)*|None)"
    r"(?:\s*,\s*(?!C\d+\b)[^\s,\[\];]+)*"
)
_SOURCE_PAGE_CITATIONS_RE = re.compile(
    rf"^(?:{_SINGLE_SOURCE_PAGE_PATTERN})(?:\s*,\s*(?:{_SINGLE_SOURCE_PAGE_PATTERN}|C\d+))*$",
    re.IGNORECASE,
)
_SHORTHAND_PAGE_RE = re.compile(
    r"^(?:p\.|pp\.|page)\s*(?:\d+(?:\s*[-–,]\s*\d+)*|None)(?:\s*,\s*[^\s,\[\];]+)*$",
    re.IGNORECASE,
)
_CHUNK_ID_MARKER_RE = re.compile(r"^[^\s,\[\];]+_p\d+_c\d+$")


def _classify_citation_bracket(
    inner: str,
    *,
    pairs: list[tuple[str, str, str]],
    known_chunk_ids: set[str],
    known_labels: set[str],
    known_citation_texts: set[str],
) -> tuple[str, str | None]:
    parts = [part.strip() for part in inner.split(";") if part.strip()]
    if not parts:
        return ("keep", None)

    kept_parts: list[str] = []
    removed_any = False
    previous_was_source_citation = False

    for part in parts:
        remaining = part
        matched_known = False
        for full, short, chunk_id in pairs:
            full_re = re.compile(rf"{re.escape(full)}(?![\w-])")
            short_re = re.compile(rf"{re.escape(short)}(?!\d)")
            cid_re = re.compile(rf"(?<![\w-]){re.escape(chunk_id)}(?![\w-])")
            if full_re.search(remaining):
                remaining = full_re.sub("", remaining).strip(" ,")
                matched_known = True
            elif short_re.search(remaining) and cid_re.search(remaining):
                remaining = cid_re.sub("", short_re.sub("", remaining)).strip(" ,")
                matched_known = True
            elif short_re.search(remaining):
                remaining = short_re.sub("", remaining).strip(" ,")
                matched_known = True

        if not remaining and matched_known:
            removed_any = True
            previous_was_source_citation = True
            continue

        is_source_cit = bool(
            remaining.casefold() in known_citation_texts
            or _SOURCE_PAGE_CITATIONS_RE.fullmatch(remaining)
            or (previous_was_source_citation and _SHORTHAND_PAGE_RE.fullmatch(remaining))
        )
        is_marker_cit = bool(
            remaining in known_labels
            or remaining in known_chunk_ids
            or _LABEL_LIST_RE.fullmatch(remaining)
            or _CHUNK_ID_MARKER_RE.fullmatch(remaining)
        )
        if is_source_cit or is_marker_cit:
            removed_any = True
            previous_was_source_citation = is_source_cit or previous_was_source_citation
            continue

        kept_parts.append(part)
        previous_was_source_citation = False

    if not removed_any:
        return ("keep", None)
    if not kept_parts:
        return ("remove", None)
    return ("replace", "[" + "; ".join(kept_parts) + "]")


def format_answer_for_display(
    answer_text: str,
    citations: list[dict] | None = None,
    *,
    retrieval_chunks: list[dict] | None = None,
    streaming: bool = False,
) -> str:
    """Remove inline citations for display while preserving technical brackets and provenance elsewhere."""
    if not answer_text:
        return answer_text

    pairs, _, known_chunk_ids, known_labels, known_citation_texts = _extract_citation_metadata(
        citations,
        retrieval_chunks,
    )

    bracket_re = re.compile(r"\[([^\[\]]+)\]")

    def _replace_mixed(match: re.Match[str]) -> str:
        action, replacement = _classify_citation_bracket(
            match.group(1),
            pairs=pairs,
            known_chunk_ids=known_chunk_ids,
            known_labels=known_labels,
            known_citation_texts=known_citation_texts,
        )
        if action == "replace" and replacement is not None:
            return replacement
        return match.group(0)

    working = bracket_re.sub(_replace_mixed, answer_text)

    remove_spans: list[tuple[int, int]] = []
    for match in bracket_re.finditer(working):
        action, _ = _classify_citation_bracket(
            match.group(1),
            pairs=pairs,
            known_chunk_ids=known_chunk_ids,
            known_labels=known_labels,
            known_citation_texts=known_citation_texts,
        )
        if action == "remove":
            start, end = match.span()
            if remove_spans and working[remove_spans[-1][1]:start].strip(" \t") in {"", ",", ";"}:
                remove_spans[-1] = (remove_spans[-1][0], end)
            else:
                remove_spans.append((start, end))

    if remove_spans:
        pieces: list[str] = []
        cursor = 0
        for start, end in remove_spans:
            ls = start
            while ls > cursor and working[ls - 1] in " \t":
                ls -= 1
            rs = end
            while rs < len(working) and working[rs] in " \t":
                rs += 1

            left_ws = working[ls:start]
            right_ws = working[end:rs]
            char_before = working[ls - 1] if ls > 0 else ""
            char_after = working[rs] if rs < len(working) else ""

            pieces.append(working[cursor:ls])
            if char_after == "" or char_after in "\r\n.,;:!?)]}":
                pass
            elif char_before == "" or char_before in "\r\n([{":
                if char_before in "\r\n" and left_ws and right_ws:
                    pieces.append(left_ws)
            elif left_ws or right_ws:
                pieces.append(" ")
            cursor = rs
        pieces.append(working[cursor:])
        working = "".join(pieces)

    if streaming:
        last_open = working.rfind("[")
        if last_open != -1 and working.find("]", last_open) == -1:
            tail = working[last_open + 1:]
            if len(tail) <= 160 and "\n" not in tail:
                ls = last_open
                while ls > 0 and working[ls - 1] in " \t":
                    ls -= 1
                working = working[:ls]

    return working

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


def _build_conversation_window(
    conversation_history: list[dict[str, Any]] | None,
    *,
    max_messages: int = CONVERSATION_HISTORY_LIMIT,
    max_chars: int = 900,
) -> str:
    """Format a bounded recent slice of conversation turns for prompt context."""
    if not conversation_history:
        return ""
    lines: list[str] = []
    for message in conversation_history[-max_messages:]:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        content = str(message.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if role == "assistant":
            content = format_answer_for_display(
                content,
                message.get("citations"),
                retrieval_chunks=(message.get("retrieval") or {}).get("chunks"),
            )
        if len(content) > max_chars:
            content = content[: max_chars - 3].rstrip() + "..."
        speaker = "User" if role == "user" else "Assistant"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def _enrich_retrieval_routing(
    retrieval: dict[str, Any],
    decision: QueryIntentDecision,
    *,
    general_knowledge_used: bool,
    workspace_evidence_used: bool,
) -> dict[str, Any]:
    existing_routing = retrieval.get("routing") if isinstance(retrieval.get("routing"), dict) else {}
    enriched = dict(retrieval)
    enriched["routing"] = {
        **existing_routing,
        **decision.to_dict(),
        "general_knowledge_used": general_knowledge_used,
        "document_sources_used": workspace_evidence_used,
    }
    return enriched


def _answer_general_conversation(
    question: str,
    *,
    decision: QueryIntentDecision,
    model: str,
    client,
    types,
    conversation_history: list[dict[str, Any]] | None,
    cache_path: Path,
    corpus_cache_id: str,
    stream_callback=None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Answer general conversation directly with Gemini without document/graph retrieval."""
    history_block = _build_conversation_window(conversation_history)
    history_section = (
        f"\n\nRecent conversation:\n{history_block}"
        if history_block
        else ""
    )
    prompt = (
        "You are Adaptive RAG, a helpful, concise conversational assistant.\n"
        "Respond naturally to the user using general knowledge and the recent conversation when relevant.\n"
        "Do not claim to cite uploaded workspace documents or invent document citations, page numbers, or filenames."
        f"{history_section}\n\nUser message:\n{question.strip()}"
    )

    cache_key = _answer_cache_key(
        prompt,
        model,
        corpus_id=corpus_cache_id,
        route_mode=INTENT_GENERAL,
    )
    retrieval_payload = {
        "chunks": [],
        "relationships": [],
        "routing": {
            **decision.to_dict(),
            "selected_route": "general_conversation",
            "document_sources_used": False,
            "general_knowledge_used": True,
        },
    }
    base_context_stats = {
        "context_chunk_count": 0,
        "original_context_chars": 0,
        "supplied_context_chars": 0,
        "context_compression_ratio": 0.0,
    }

    if use_cache:
        cached = _read_cached_answer(cache_key, cache_path)
        if cached:
            answer_text = cached["answer"]
            if stream_callback:
                stream_callback(answer_text)
            return {
                "question": question.strip(),
                "answer": answer_text,
                "citations": [],
                "model": cached.get("model", model),
                "intent": INTENT_GENERAL,
                "routing": decision.to_dict(),
                "retrieval": retrieval_payload,
                "timings": {
                    "retrieval_seconds": 0.0,
                    "generation_seconds": 0.0,
                    "model_request_seconds": 0.0,
                    "request_pacing_seconds": 0.0,
                    "retry_wait_seconds": 0.0,
                    "generation_attempts": 0,
                    "cache_hit": True,
                    **base_context_stats,
                },
            }

    try:
        response, generation_timing, streamed_text = _generate_with_retries(
            client=client,
            model=model,
            prompt=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="text/plain",
                max_output_tokens=400,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            ),
            stream_callback=stream_callback,
            plain_text=True,
        )
    except GenerationRequestError as error:
        error.timings.update(base_context_stats)
        raise

    answer_text = (getattr(response, "text", None) or "").strip()
    if not answer_text:
        raise ValueError("Gemini returned an empty answer.")

    if stream_callback and not streamed_text:
        stream_callback(answer_text)

    if use_cache:
        _write_cached_answer(
            cache_key,
            {
                "answer": answer_text,
                "citations": [],
                "model": model,
                "intent": INTENT_GENERAL,
            },
            cache_path,
        )

    return {
        "question": question.strip(),
        "answer": answer_text,
        "citations": [],
        "model": model,
        "intent": INTENT_GENERAL,
        "routing": decision.to_dict(),
        "retrieval": retrieval_payload,
        "timings": {
            "retrieval_seconds": 0.0,
            **generation_timing,
            "cache_hit": False,
            **base_context_stats,
        },
    }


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
    cache_path: Path | None = None,
    conversation_history: list[dict[str, Any]] | None = None,
    enable_routing: bool = False,
    workspace_profile: WorkspaceProfile | None = None,
) -> dict:
    """Route optional conversation intent, retrieve workspace evidence when needed, and generate an answer."""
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
    if retriever is None and (not enable_routing or retrieval_result is None):
        retriever = HybridRetriever(client=client)
    cache_path = _resolve_answer_cache_path(cache_path, retriever)
    corpus_cache_id = _resolve_corpus_cache_id(cache_path, retriever)

    if enable_routing and retrieval_result is None:
        active_profile = workspace_profile or build_workspace_profile(retriever=retriever)
        decision = classify_query_intent(
            question,
            conversation_history=conversation_history,
            workspace_profile=active_profile,
        )
    else:
        decision = QueryIntentDecision(
            intent=INTENT_WORKSPACE_RAG,
            reason="direct grounded RAG execution",
            classifier="direct",
            resolved_query=question.strip(),
            needs_retrieval=True,
            allow_general_knowledge=False,
        )

    if decision.intent == INTENT_GENERAL:
        return _answer_general_conversation(
            question,
            decision=decision,
            model=model,
            client=client,
            types=types,
            conversation_history=conversation_history,
            cache_path=cache_path,
            corpus_cache_id=corpus_cache_id,
            stream_callback=stream_callback,
            use_cache=use_cache,
        )

    if retrieval_result is None:
        retrieval_started = time.perf_counter()
        retrieval = retriever.retrieve(
            decision.resolved_query,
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
        if decision.intent == INTENT_MIXED:
            return _answer_general_conversation(
                question,
                decision=decision,
                model=model,
                client=client,
                types=types,
                conversation_history=conversation_history,
                cache_path=cache_path,
                corpus_cache_id=corpus_cache_id,
                stream_callback=stream_callback,
                use_cache=use_cache,
            )
        answer = "I could not find supporting passages in the indexed document."
        if stream_callback:
            stream_callback(answer)
        enriched_retrieval = _enrich_retrieval_routing(
            retrieval,
            decision,
            general_knowledge_used=False,
            workspace_evidence_used=False,
        )
        return {
            "question": question.strip(),
            "answer": answer,
            "citations": [],
            "intent": decision.intent,
            "routing": decision.to_dict(),
            "retrieval": enriched_retrieval,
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
            else _compress_context_text(decision.resolved_query, source_text)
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
    eligible_for_comparison_retry = (
        decision.intent == INTENT_WORKSPACE_RAG and len(required_comparison_sources) >= 2
    )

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

    history_block = _build_conversation_window(conversation_history) if enable_routing else ""
    history_section = (
        f"\n    Recent conversation:\n    {history_block}\n"
        if history_block and (decision.intent == INTENT_MIXED or decision.resolved_query != question.strip())
        else ""
    )

    if decision.intent == INTENT_MIXED:
        prompt = f"""Answer the user's question by combining workspace document evidence with clear general knowledge or simplified explanation where appropriate.

    Rules:
    - Ground facts about the workspace topic accurately in the supplied document evidence and graph facts, citing those document-backed claims inline with evidence labels such as [C1] or [C1, C2].
    - Use general model knowledge for plain-language explanations, broader conceptual background, historical significance, or comparisons with modern/external examples not covered by the documents.
    - Keep document-supported facts clearly distinct from general background or comparisons (for example, clarify what the workspace documents establish vs. general context).
    - Never invent or attach document citations ([C1], etc.) to claims that come only from general model knowledge.
    - Do not expand evidence labels into source names or page numbers in the answer text.
    - Return only valid JSON with this exact shape:
    {{"answer": "...", "citations": ["C1", "C2"]}}
{history_section}
    Question:
    {question.strip()}

    Document evidence:
    {chr(10).join(context_chunks)}

    Graph facts:
    {chr(10).join(graph_facts) if graph_facts else "No matching graph relationships were retrieved."}
    """
    else:
        prompt = f"""Answer the question using only the supplied document evidence and graph facts.

    Rules:
    - Use only facts directly supported by the supplied evidence. Do not use outside knowledge or invent details.
    - Answer every part of the question that the evidence supports.
    - If the evidence supports only part of a broad question, answer that part and clearly identify what the evidence does not establish.
    - Do not discard supported information merely because some requested details are missing.
    - Abstain only when the supplied evidence contains no meaningful facts that answer the question.
    - When abstaining, say exactly: "The supplied evidence is insufficient to answer this question." Return an empty citations list.
    - For questions comparing multiple documents, present the relevant evidence from each document separately before drawing a comparison. Do not abstain merely because supporting facts come from different documents.
    - For questions asking which items or components, provide a concise list of each distinct item directly supported by the evidence.
    - State each item's documented role once. Do not repeat the same fact.
    - Include relevant graph facts when they add a distinct, supported relationship.
    - Distinguish a control system from the components it controls.
    - Match the exact scope and property asked in the question.
    - Do not present a value or property stated for an individual component as a value or property of the entire system unless the evidence explicitly establishes that relationship.
    - If the evidence provides a related but non-equivalent value, do not present it as the requested value. Clearly identify the limitation and answer any other supported parts of the question.
    - If evidence provides related design details but not a complete explanation, present those details precisely rather than inferring missing relationships.
    - If evidence provides related design details but not a complete explanation, present those details precisely rather than inferring missing relationships.
    - For questions asking for a maximum, minimum, limit, or range, verify that the evidence explicitly describes that same limit or range for the requested subject.
    - Cite every factual claim inline using one or more evidence labels, for example [C1] or [C1, C2].
    - Use only evidence labels present in the supplied context.
    - Do not expand evidence labels into source names or page numbers in the answer text.
    - Return only valid JSON with this exact shape:
    {{"answer": "...", "citations": ["C1", "C2"]}}
{history_section}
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

    cache_key = _answer_cache_key(
        prompt,
        model,
        corpus_id=corpus_cache_id,
        route_mode=decision.intent,
    )
    if use_cache:
        cached = _read_cached_answer(cache_key, cache_path)
        if cached:
            display_answer = _strip_chunk_ids_from_answer(
                cached["answer"],
                cached.get("citations"),
                retrieval_chunks=retrieval.get("chunks"),
            )
            if stream_callback:
                stream_callback(display_answer)
            enriched_retrieval = _enrich_retrieval_routing(
                retrieval,
                decision,
                general_knowledge_used=(decision.intent == INTENT_MIXED),
                workspace_evidence_used=bool(cached.get("citations")),
            )
            return {
                "question": question.strip(),
                "answer": display_answer,
                "citations": cached["citations"],
                "model": cached.get("model", model),
                "intent": decision.intent,
                "routing": decision.to_dict(),
                "retrieval": enriched_retrieval,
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

    marker_pattern = re.compile(r"\[(C\d+(?:\s*[,;]\s*C\d+)*)\]")

    def render_marker(match_or_text):
        marker_text = (
            match_or_text.group(1)
            if hasattr(match_or_text, "group")
            else match_or_text
        )
        citation_ids = re.findall(r"C\d+", marker_text)
        rendered = list(dict.fromkeys(
            f"{labels[citation]['source']}, p. {labels[citation]['page']}"
            for citation in citation_ids
            if citation in labels
        ))
        return "[" + "; ".join(rendered) + "]" if rendered else ""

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
            marker_renderer=lambda text: marker_pattern.sub(render_marker, text),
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
    if decision.intent == INTENT_WORKSPACE_RAG:
        answer, graph_citations = _supplement_missing_graph_facts(
            answer,
            retrieval.get("relationships", []),
            labels,
        )
    else:
        graph_citations = []

    requested_citations = generated.get("citations", [])
    if not isinstance(requested_citations, list):
        requested_citations = []
    marker_citations = []
    for match in marker_pattern.finditer(answer):
        marker_citations.extend(re.findall(r"C\d+", match.group(1)))
    valid_ids = list(dict.fromkeys(
        citation for citation in [*requested_citations, *marker_citations, *graph_citations]
        if isinstance(citation, str) and citation in labels
    ))
    if (
        decision.intent == INTENT_WORKSPACE_RAG
        and answer
        and selected
        and not valid_ids
        and not _is_explicit_abstention(answer)
    ):
        raise ValueError("Gemini returned an answer without a valid evidence citation.")

    if decision.intent == INTENT_WORKSPACE_RAG:
        missing_inline_ids = [citation for citation in valid_ids if citation not in marker_citations]
        if answer and missing_inline_ids:
            answer = answer.rstrip() + f" [{', '.join(missing_inline_ids)}]"

    citation_records = [
        {"label": citation, **labels[citation]}
        for citation in valid_ids
    ]

    answer = marker_pattern.sub(render_marker, answer)

    if stream_callback:
        if streamed_answer and answer.startswith(streamed_answer):
            remaining = answer[len(streamed_answer):]
            if remaining:
                stream_callback(remaining)
        elif not streamed_answer:
            stream_callback(answer)
    if use_cache:
        _write_cached_answer(
            cache_key,
            {
                "answer": answer,
                "citations": citation_records,
                "model": model,
                "intent": decision.intent,
            },
            cache_path,
        )
    timings = {
        "retrieval_seconds": retrieval_seconds,
        **generation_timing,
        "cache_hit": False,
        **context_stats,
    }
    if semantic_retry_error:
        timings["semantic_retry_error"] = semantic_retry_error
    enriched_retrieval = _enrich_retrieval_routing(
        retrieval,
        decision,
        general_knowledge_used=(decision.intent == INTENT_MIXED),
        workspace_evidence_used=bool(citation_records),
    )
    return {
        "question": question.strip(),
        "answer": answer,
        "citations": citation_records,
        "model": model,
        "intent": decision.intent,
        "routing": decision.to_dict(),
        "retrieval": enriched_retrieval,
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

