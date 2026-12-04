"""Framework-agnostic conversational intent routing for Adaptive RAG."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .reranker import content_terms

INTENT_GENERAL = "general"
INTENT_WORKSPACE_RAG = "workspace_rag"
INTENT_MIXED = "mixed"

# Common everyday nouns that should not classify a question as workspace-specific by themselves.
_GENERIC_SINGLE_NOUNS = frozenset({
    "aircraft",
    "altitude",
    "amount",
    "analysis",
    "approach",
    "area",
    "article",
    "case",
    "condition",
    "conditions",
    "control",
    "controls",
    "cost",
    "data",
    "design",
    "detail",
    "details",
    "device",
    "document",
    "effect",
    "effects",
    "energy",
    "engine",
    "engines",
    "example",
    "factor",
    "feature",
    "figure",
    "flight",
    "flow",
    "fluid",
    "fuel",
    "function",
    "gas",
    "group",
    "heat",
    "history",
    "impact",
    "information",
    "issue",
    "length",
    "level",
    "limit",
    "load",
    "machine",
    "material",
    "measurement",
    "method",
    "model",
    "models",
    "number",
    "object",
    "operation",
    "part",
    "parts",
    "performance",
    "phase",
    "platform",
    "point",
    "power",
    "pressure",
    "problem",
    "process",
    "program",
    "property",
    "range",
    "rate",
    "ratio",
    "report",
    "research",
    "result",
    "results",
    "role",
    "section",
    "size",
    "source",
    "speed",
    "stage",
    "state",
    "structure",
    "study",
    "subject",
    "surface",
    "system",
    "systems",
    "table",
    "technology",
    "temperature",
    "term",
    "test",
    "tests",
    "theory",
    "time",
    "tool",
    "type",
    "unit",
    "value",
    "vehicle",
    "vehicles",
    "weight",
    "width",
    "work",
})

_CONVERSATIONAL_RE = re.compile(
    r"^\s*(?:"
    r"h(?:i|ello|ey)(?:\s+there)?|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+(?:you|things|you\s+doing)|"
    r"what'?s\s+up|"
    r"how'?s\s+it\s+going|"
    r"thank(?:s|\s+you)(?:\s+(?:so\s+much|very\s+much|a\s+lot))?|"
    r"(?:you'?re\s+)?welcome|"
    r"bye|goodbye|see\s+you|"
    r"who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help\s+me|"
    r"(?:ok|okay|alright|got\s+it|understood|nice|great|awesome|cool)"
    r")[\s!.,?]*$",
    re.IGNORECASE,
)

_EXPLICIT_WORKSPACE_RE = re.compile(
    r"\b(?:"
    r"(?:in|from|according\s+to|based\s+on|what\s+does|what\s+did|mention(?:ed|s)?\s+in|"
    r"stated?\s+in|described\s+in|reported\s+in)\s+(?:the\s+|this\s+|these\s+)?"
    r"(?:document|documents|pdf|pdfs|paper|papers|report|reports|manual|manuals|"
    r"study|studies|article|articles|file|files|workspace|knowledge\s+graph|graph|text|context)|"
    r"uploaded\s+(?:document|documents|pdf|pdfs|file|files)|"
    r"(?:quote|cite)\s+(?:the\s+)?(?:source|sources|document|page)"
    r")\b",
    re.IGNORECASE,
)

_MIXED_EXPANSION_RE = re.compile(
    r"\b(?:"
    r"in\s+(?:simpler|simple|plain|everyday|layman'?s?)\s+(?:terms|language|words)|"
    r"explain\s+(?:it|that|this)\s+simply|"
    r"eli5|"
    r"compare(?:d)?\s+(?:it|that|this|[\w-]+)\s+(?:with|to)\s+(?:modern|today'?s|other|current|typical|conventional)|"
    r"(?:modern|today'?s|real[- ]world|broader)\s+(?:aircraft|jets?|planes?|systems?|vehicles?|technology|context|perspective)|"
    r"how\s+does\s+(?:it|that|this|[\w-]+)\s+work\s+in\s+general|"
    r"in\s+general\s+terms|"
    r"why\s+is\s+(?:that|it|this)\s+(?:important|significant)|"
    r"why\s+does\s+(?:that|it|this)\s+matter|"
    r"can\s+you\s+elaborate|"
    r"elaborate\s+on\s+(?:that|this|it)|"
    r"broader\s+(?:historical\s+)?significance"
    r")\b",
    re.IGNORECASE,
)

_FOLLOWUP_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|they|them|their|this|that|those|these|such)\b"
    r"|^\s*(?:and|also|what\s+about|how\s+about|elaborate|clarify|summarize|simplify|tell\s+me\s+more)\b",
    re.IGNORECASE,
)

_GENERAL_CONCEPTUAL_RE = re.compile(
    r"^\s*(?:"
    r"what\s+is\s+(?:a|an)\s+|"
    r"what\s+are\s+|"
    r"how\s+(?:do|does)\s+(?:a|an)\s+|"
    r"how\s+do\s+|"
    r"define\s+|"
    r"explain\s+|"
    r"who\s+(?:developed|created|invented|founded|wrote|built)\s+|"
    r"why\s+(?:is|are|do|does)\s+|"
    r"can\s+you\s+(?:explain|tell\s+me\s+about|summarize|write|help)|"
    r"recommend\s+"
    r")",
    re.IGNORECASE,
)

_CLOSED_SET_OR_SPECIFIC_WORKSPACE_RE = re.compile(
    r"\b(?:"
    r"which\s+[\w-]+(?:\s+[\w-]+){0,3}\s+(?:were|was|are|is|used)|"
    r"the\s+proposed\b|"
    r"this\s+(?:study|paper|report|document|system|design|test|configuration)|"
    r"described\s+here\b|"
    r"recommended\s+(?:for|by|in)\b|"
    r"concluding\s+remarks\b|"
    r"reference\s+\d+"
    r")\b",
    re.IGNORECASE,
)


def _normalize_alias_tokens(source: str) -> set[str]:
    stem = Path(source).stem.casefold()
    tokens = re.findall(r"[a-z]+|[0-9]+", stem)
    aliases: set[str] = set()
    if len(stem) >= 3:
        aliases.add(stem)
    for token in tokens:
        if len(token) >= 4 and token not in _GENERIC_SINGLE_NOUNS:
            aliases.add(token)
    for idx in range(len(tokens)):
        for end in range(idx + 2, min(len(tokens), idx + 3) + 1):
            joined = "".join(tokens[idx:end])
            if len(joined) >= 3 and re.search(r"[a-z]", joined) and re.search(r"\d", joined):
                aliases.add(joined)
    return aliases


def _is_distinctive_entity_name(name: str) -> bool:
    cleaned = name.strip()
    if len(cleaned) < 2:
        return False
    words = re.findall(r"[A-Za-z0-9-]+", cleaned)
    if not words:
        return False
    if len(words) >= 2:
        return any(w.casefold() not in _GENERIC_SINGLE_NOUNS for w in words)
    token = words[0]
    if token.casefold() in _GENERIC_SINGLE_NOUNS:
        return False
    has_digit = any(ch.isdigit() for ch in token)
    is_acronym = token.isupper() and len(token) >= 2
    is_hyphenated = "-" in token and len(token) >= 4
    return has_digit or is_acronym or is_hyphenated or len(token) >= 6


@dataclass(frozen=True)
class WorkspaceProfile:
    """Lightweight local vocabulary and entity signature of a workspace."""

    source_names: tuple[str, ...] = ()
    source_aliases: frozenset[str] = frozenset()
    distinctive_entities: tuple[str, ...] = ()
    term_doc_frequency: dict[str, int] = field(default_factory=dict)
    corpus_size: int = 0

    @property
    def is_populated(self) -> bool:
        return self.corpus_size > 0 or bool(self.distinctive_entities or self.source_names)


def build_workspace_profile(
    *,
    chunks: list[dict[str, Any]] | None = None,
    graph: dict[str, Any] | None = None,
    retriever: Any = None,
) -> WorkspaceProfile:
    """Build a WorkspaceProfile from a HybridRetriever or raw chunks/graph dicts."""
    if retriever is not None:
        chunks = getattr(retriever, "chunks", None) if chunks is None else chunks
        if graph is None and hasattr(retriever, "graph"):
            graph = getattr(retriever, "graph", None)

    chunk_list = chunks or []
    graph_dict = graph if isinstance(graph, dict) else {}

    source_set: set[str] = set()
    aliases: set[str] = set()
    tdf: dict[str, int] = {}

    for chunk in chunk_list:
        if not isinstance(chunk, dict):
            continue
        source = chunk.get("source")
        if isinstance(source, str) and source.strip():
            source_set.add(source.strip())
            aliases.update(_normalize_alias_tokens(source))
        text = chunk.get("text", "")
        if isinstance(text, str) and text.strip():
            for term in content_terms(text):
                tdf[term] = tdf.get(term, 0) + 1

    entities: list[str] = []
    seen_entities: set[str] = set()
    for node in graph_dict.get("nodes", []):
        if not isinstance(node, dict):
            continue
        candidates = [node.get("name", ""), *(node.get("aliases") or [])]
        for candidate in candidates:
            if not isinstance(candidate, str):
                continue
            cand = candidate.strip()
            folded = cand.casefold()
            if folded not in seen_entities and _is_distinctive_entity_name(cand):
                seen_entities.add(folded)
                entities.append(cand)

    return WorkspaceProfile(
        source_names=tuple(sorted(source_set)),
        source_aliases=frozenset(aliases),
        distinctive_entities=tuple(sorted(entities, key=lambda item: (-len(item), item.casefold()))),
        term_doc_frequency=tdf,
        corpus_size=len(chunk_list),
    )


@dataclass(frozen=True)
class QueryIntentDecision:
    """Observable result of conversational intent routing."""

    intent: str
    reason: str
    classifier: str
    resolved_query: str
    needs_retrieval: bool
    allow_general_knowledge: bool
    matched_entities: tuple[str, ...] = ()
    matched_sources: tuple[str, ...] = ()
    matched_terms: tuple[str, ...] = ()
    prior_intent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "reason": self.reason,
            "classifier": self.classifier,
            "resolved_query": self.resolved_query,
            "needs_retrieval": self.needs_retrieval,
            "allow_general_knowledge": self.allow_general_knowledge,
            "matched_entities": list(self.matched_entities),
            "matched_sources": list(self.matched_sources),
            "matched_terms": list(self.matched_terms),
            "prior_intent": self.prior_intent,
        }


def _match_workspace_signals(
    question: str,
    profile: WorkspaceProfile | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], float]:
    if profile is None or not profile.is_populated:
        return (), (), (), 0.0

    folded = question.casefold()
    compact = "".join(re.findall(r"[a-z0-9]+", folded))

    matched_sources = tuple(
        sorted(
            alias
            for alias in profile.source_aliases
            if alias and (
                re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", folded)
                or (len(alias) >= 4 and alias in compact)
            )
        )
    )

    matched_entities = tuple(
        entity
        for entity in profile.distinctive_entities
        if re.search(rf"(?<!\w){re.escape(entity.casefold())}(?!\w)", folded)
    )

    q_terms = content_terms(question)
    matched_terms = tuple(
        sorted(term for term in q_terms if profile.term_doc_frequency.get(term, 0) > 0)
    )

    corpus_size = max(profile.corpus_size, 1)
    specific_matched = [t for t in matched_terms if t not in _GENERIC_SINGLE_NOUNS]
    specificity = 0.0
    if q_terms:
        idf_sum = sum(
            math.log((corpus_size + 1) / (profile.term_doc_frequency.get(t, 0) + 1)) + 1.0
            for t in matched_terms
        )
        specificity = (len(matched_terms) / len(q_terms)) * (idf_sum / max(len(q_terms), 1))
        if specific_matched:
            specificity += 0.35 * len(specific_matched)

    return matched_sources, matched_entities[:6], matched_terms[:8], specificity


def _extract_last_turn_context(
    conversation_history: list[dict[str, Any]] | None,
    profile: WorkspaceProfile | None,
) -> tuple[str | None, str | None, tuple[str, ...]]:
    if not conversation_history:
        return None, None, ()

    last_user: str | None = None
    last_intent: str | None = None
    last_entities: list[str] = []

    for msg in reversed(conversation_history):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            routing = (msg.get("retrieval") or {}).get("routing") or {}
            msg_intent = msg.get("intent") or routing.get("intent")
            if isinstance(msg_intent, str) and msg_intent in {
                INTENT_GENERAL,
                INTENT_WORKSPACE_RAG,
                INTENT_MIXED,
            }:
                resolved_intent = msg_intent
            elif msg.get("citations") or (msg.get("retrieval") or {}).get("chunks"):
                resolved_intent = INTENT_WORKSPACE_RAG
            else:
                resolved_intent = INTENT_GENERAL

            if last_intent is None:
                last_intent = resolved_intent
                for ent in routing.get("matched_entities") or ():
                    if isinstance(ent, str) and ent not in last_entities:
                        last_entities.append(ent)
            elif resolved_intent != last_intent and resolved_intent == INTENT_GENERAL:
                break
        elif role == "user":
            text = str(msg.get("content") or "").strip()
            if not text or _CONVERSATIONAL_RE.fullmatch(text):
                continue
            if last_user is None:
                last_user = text
            if profile is not None:
                _, turn_entities, _, _ = _match_workspace_signals(text, profile)
                for ent in turn_entities:
                    if ent not in last_entities:
                        last_entities.append(ent)
            if last_entities and last_user is not None and last_intent is not None:
                break

    if last_intent is None and last_user is not None:
        inferred = classify_query_intent(last_user, conversation_history=None, workspace_profile=profile)
        last_intent = inferred.intent

    return last_intent, last_user, tuple(last_entities[:4])


def _rewrite_followup_query(
    question: str,
    last_user_question: str | None,
    last_entities: tuple[str, ...],
) -> str:
    clean_q = question.strip()
    if last_entities:
        anchor = ", ".join(last_entities[:3])
        if not any(ent.casefold() in clean_q.casefold() for ent in last_entities[:3]):
            return f"{anchor}: {clean_q}"
    if last_user_question:
        return f"{last_user_question.strip()} — {clean_q}"
    return clean_q


def classify_query_intent(
    question: str,
    *,
    conversation_history: list[dict[str, Any]] | None = None,
    workspace_profile: WorkspaceProfile | None = None,
) -> QueryIntentDecision:
    """Route a chat turn into 'general', 'workspace_rag', or 'mixed' without network calls."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    clean_q = question.strip()
    matched_sources, matched_entities, matched_terms, specificity = _match_workspace_signals(
        clean_q,
        workspace_profile,
    )
    has_explicit_doc_cue = bool(_EXPLICIT_WORKSPACE_RE.search(clean_q) or matched_sources)
    has_mixed_cue = bool(_MIXED_EXPANSION_RE.search(clean_q))

    # 1. Explicit document / workspace references take priority.
    if has_explicit_doc_cue:
        if has_mixed_cue:
            return QueryIntentDecision(
                intent=INTENT_MIXED,
                reason="explicit workspace reference paired with general explanation or comparison",
                classifier="heuristic",
                resolved_query=clean_q,
                needs_retrieval=True,
                allow_general_knowledge=True,
                matched_entities=matched_entities,
                matched_sources=matched_sources,
                matched_terms=matched_terms,
            )
        return QueryIntentDecision(
            intent=INTENT_WORKSPACE_RAG,
            reason="explicit document or workspace source reference",
            classifier="heuristic",
            resolved_query=clean_q,
            needs_retrieval=True,
            allow_general_knowledge=False,
            matched_entities=matched_entities,
            matched_sources=matched_sources,
            matched_terms=matched_terms,
        )

    # 2. Pure conversational greetings, acknowledgements, and assistant meta questions.
    if _CONVERSATIONAL_RE.fullmatch(clean_q):
        return QueryIntentDecision(
            intent=INTENT_GENERAL,
            reason="greeting, acknowledgement, or conversational small talk",
            classifier="heuristic",
            resolved_query=clean_q,
            needs_retrieval=False,
            allow_general_knowledge=True,
            matched_entities=matched_entities,
            matched_sources=matched_sources,
            matched_terms=matched_terms,
        )

    # 3. Conversation context resolution for follow-ups and anaphora (it / that / they / elaborate / compare).
    last_intent, last_user, last_entities = _extract_last_turn_context(
        conversation_history,
        workspace_profile,
    )
    is_followup = bool(_FOLLOWUP_ANAPHORA_RE.search(clean_q))
    has_new_distinct_entity = bool(matched_entities)

    if last_intent is not None and is_followup and not has_new_distinct_entity:
        if last_intent == INTENT_GENERAL:
            return QueryIntentDecision(
                intent=INTENT_GENERAL,
                reason="follow-up anchored to prior general conversation turn",
                classifier="context",
                resolved_query=clean_q,
                needs_retrieval=False,
                allow_general_knowledge=True,
                matched_entities=matched_entities,
                matched_sources=matched_sources,
                matched_terms=matched_terms,
                prior_intent=last_intent,
            )

        rewritten = _rewrite_followup_query(clean_q, last_user, last_entities)
        if has_mixed_cue:
            return QueryIntentDecision(
                intent=INTENT_MIXED,
                reason="contextual follow-up combining workspace entity with general explanation or comparison",
                classifier="context",
                resolved_query=rewritten,
                needs_retrieval=True,
                allow_general_knowledge=True,
                matched_entities=last_entities,
                matched_sources=matched_sources,
                matched_terms=matched_terms,
                prior_intent=last_intent,
            )
        return QueryIntentDecision(
            intent=INTENT_WORKSPACE_RAG,
            reason="contextual factual follow-up anchored to prior workspace topic",
            classifier="context",
            resolved_query=rewritten,
            needs_retrieval=True,
            allow_general_knowledge=False,
            matched_entities=last_entities,
            matched_sources=matched_sources,
            matched_terms=matched_terms,
            prior_intent=last_intent,
        )

    # 4. Direct workspace-entity queries (with or without mixed expansion).
    if matched_entities:
        if has_mixed_cue:
            return QueryIntentDecision(
                intent=INTENT_MIXED,
                reason="workspace entity paired with general explanation or modern comparison",
                classifier="workspace_signals",
                resolved_query=clean_q,
                needs_retrieval=True,
                allow_general_knowledge=True,
                matched_entities=matched_entities,
                matched_sources=matched_sources,
                matched_terms=matched_terms,
                prior_intent=last_intent,
            )
        return QueryIntentDecision(
            intent=INTENT_WORKSPACE_RAG,
            reason="matches distinctive workspace graph entity",
            classifier="workspace_signals",
            resolved_query=clean_q,
            needs_retrieval=True,
            allow_general_knowledge=False,
            matched_entities=matched_entities,
            matched_sources=matched_sources,
            matched_terms=matched_terms,
            prior_intent=last_intent,
        )

    # 5. Closed-set / study-specific queries matching workspace vocabulary (e.g. "Which aircraft were used for training?").
    if matched_terms and _CLOSED_SET_OR_SPECIFIC_WORKSPACE_RE.search(clean_q):
        return QueryIntentDecision(
            intent=INTENT_WORKSPACE_RAG,
            reason="closed-set or corpus-specific question matching workspace vocabulary",
            classifier="workspace_signals",
            resolved_query=clean_q,
            needs_retrieval=True,
            allow_general_knowledge=False,
            matched_entities=matched_entities,
            matched_sources=matched_sources,
            matched_terms=matched_terms,
            prior_intent=last_intent,
        )

    # 6. Universal / conceptual general-knowledge questions without distinctive entities.
    # Avoid brittle keyword matches (e.g., "What is an aircraft?" in an aviation corpus).
    if _GENERAL_CONCEPTUAL_RE.match(clean_q) and not re.match(r"^\s*what\s+is\s+the\b", clean_q, re.I):
        return QueryIntentDecision(
            intent=INTENT_GENERAL,
            reason="general conceptual or encyclopedic question without distinctive workspace entities",
            classifier="heuristic",
            resolved_query=clean_q,
            needs_retrieval=False,
            allow_general_knowledge=True,
            matched_entities=matched_entities,
            matched_sources=matched_sources,
            matched_terms=matched_terms,
            prior_intent=last_intent,
        )

    # 7. Remaining definite / domain-specific queries: route to RAG only when corpus vocabulary signals support relevance.
    if workspace_profile is not None and workspace_profile.is_populated:
        q_terms = content_terms(clean_q)
        non_generic_matches = [t for t in matched_terms if t not in _GENERIC_SINGLE_NOUNS]
        definite_ref = bool(
            re.search(
                r"\bwhat\s+(?:is|was|are|were|does|did)\b.*\bthe\s+[a-z0-9-]+"
                r"|\bwhat\s+does\s+[a-z0-9-]+\s+say\b",
                clean_q,
                re.I,
            )
        )
        strong_overlap = (
            len(matched_terms) / max(len(q_terms), 1) >= 0.5
            and (
                len(non_generic_matches) >= 2
                or any(workspace_profile.term_doc_frequency.get(t, 0) >= 2 for t in non_generic_matches)
            )
        )
        if (
            (definite_ref and non_generic_matches)
            or (len(non_generic_matches) >= 2 and specificity >= 1.6)
            or (strong_overlap and not re.match(r"^\s*(?:what\s+is|who\s+is|explain)\s+", clean_q, re.I))
        ):
            return QueryIntentDecision(
                intent=INTENT_WORKSPACE_RAG,
                reason="corpus-specific terminology matches workspace documents",
                classifier="workspace_signals",
                resolved_query=clean_q,
                needs_retrieval=True,
                allow_general_knowledge=False,
                matched_entities=matched_entities,
                matched_sources=matched_sources,
                matched_terms=matched_terms,
                prior_intent=last_intent,
            )

    return QueryIntentDecision(
        intent=INTENT_GENERAL,
        reason="no distinctive workspace entity or document grounding required",
        classifier="ambiguous_fallback",
        resolved_query=clean_q,
        needs_retrieval=False,
        allow_general_knowledge=True,
        matched_entities=matched_entities,
        matched_sources=matched_sources,
        matched_terms=matched_terms,
        prior_intent=last_intent,
    )
