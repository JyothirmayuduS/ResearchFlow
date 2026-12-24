"""Universal Conversation Memory & Reference Resolution Engine.

Operates deterministically (zero LLM calls, zero paid services, <5ms) over the
COMPLETE persisted conversation history (`req.messages`) so ResearchFlow never:
  - Silently forgets turns older than the last 12 messages.
  - Truncates multi-option candidate lists mid-list.
  - Corrupts ordinal positions ("first one", "third one", "#2", "last one").
  - Replaces previously discussed candidates with unrelated alternatives.
  - Loses user constraints, decisions, or corrections across long conversations.

Domain-free: works across arbitrary research and non-research conversations.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from .research_intent import parse_research_intent

OperationType = Literal[
    "none",
    "shortlist",
    "rank",
    "compare",
    "refine",
    "implement",
    "select",
    "continue",
    "correct",
    "topic_change",
]

_GENERIC_HEADING_SKIP = re.compile(
    r"^(?:next\s+(?:steps?|action)|clarifying\s+questions?|quick\s+clarification|questions?|"
    r"how\s+to\s+choose|summary|note|important\s+(?:note|caveat)|citations?|verified\s+literature|"
    r"dataset\s+sources?|requested\s+timeline|recommended\s+(?:literature\s+)?search\s+queries|"
    r"conclusion|overview|references?|limitations?|risks?|assumptions?|teaching\s+note|"
    r"why\s+this\s+matters|evaluation(?:\s+protocol)?|baseline)\b",
    re.I,
)

# Match numbered/lettered items in EXACT document appearance order:
#   - Heading: "### 1. Title", "## Option B: Title", "### Direction 3 — Title"
#   - Table row: "| 1. Title | ..."
#   - List item: "1. **Title**: ...", "**1. Title**", "1) Title"
_HEADING_ITEM_RE = re.compile(
    r"^[ \t]*#{2,4}[ \t]+(?P<marker>(?:option|idea|direction)?[ \t]*(?:\d+|[A-J]))[:.)\-–—]+[ \t]+(?P<body>[^\n]{3,140})$",
    re.M | re.I,
)
_TABLE_ITEM_RE = re.compile(
    r"^[ \t]*\|[ \t]*(?P<marker>(?:option|idea|direction)?[ \t]*(?:\d+|[A-J])[:.)]?)[ \t]+(?P<body>[^|\n]{3,110})\|",
    re.M | re.I,
)
_LIST_ITEM_RE = re.compile(
    r"^[ \t]*(?:\*\*)?(?P<marker>\d{1,2})[.)][ \t]+(?:\*\*)?(?P<body>[^\n]{3,160})$",
    re.M,
)
_OPTION_LINE_RE = re.compile(
    r"^[ \t]*(?:\*\*)?(?:Option|Idea|Direction)[ \t]+(?P<marker>[A-J1-9])[:.)\-–—]+[ \t]*(?P<body>[^\n]{3,140})$",
    re.M | re.I,
)

_ORDINAL_WORDS = {
    "first": 1, "1st": 1, "one": 1, "a": 1,
    "second": 2, "2nd": 2, "two": 2, "b": 2,
    "third": 3, "3rd": 3, "three": 3, "c": 3,
    "fourth": 4, "4th": 4, "four": 4, "d": 4,
    "fifth": 5, "5th": 5, "five": 5, "e": 5,
    "sixth": 6, "6th": 6, "six": 6, "f": 6,
    "seventh": 7, "7th": 7, "seven": 7, "g": 7,
    "eighth": 8, "8th": 8, "eight": 8, "h": 8,
    "ninth": 9, "9th": 9, "nine": 9, "i": 9,
    "tenth": 10, "10th": 10, "ten": 10, "j": 10,
}

_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_STOP_MATCH_TOKENS = frozenset(
    """
    the and for with from that this these those your our about into over under
    what which who where when how why can could should would will shall may
    option options idea ideas direction directions project projects candidate
    candidates list lists item items first second third fourth fifth last one
    ones from compare shortlist rank refine explain implement build tell more
    give best top using based analysis study paper research
    """.split()
)


class IndexedEntity(BaseModel):
    ordinal: int
    label: str
    snippet: str = ""
    turn_index: int
    list_id: int


class CandidateList(BaseModel):
    list_id: int
    turn_index: int
    role: str
    items: list[IndexedEntity] = Field(default_factory=list)
    heading: str = ""


class ConversationMemory(BaseModel):
    total_turns: int = 0
    candidate_lists: list[CandidateList] = Field(default_factory=list)
    retained_constraints: list[str] = Field(default_factory=list)
    retained_budget: str | None = None
    retained_timeline: str | None = None
    relevant_older_turns: list[dict[str, Any]] = Field(default_factory=list)
    dropped_turn_count: int = 0


class ReferenceResolution(BaseModel):
    resolved: bool = False
    ambiguous: bool = False
    operation: OperationType = "none"
    target_list_id: int | None = None
    resolved_entities: list[IndexedEntity] = Field(default_factory=list)
    clarification_question: str | None = None
    resolution_note: str = ""


def _clean_label(raw: str) -> str:
    text = re.sub(r"\*+", "", raw or "")
    text = re.sub(r"`+", "", text)
    # Trim trailing colon/dash/explanation after a clear separator for compact label.
    text = re.split(r"(?:\s+[-–—:]\s+|\s*\.\s+)", text, maxsplit=1)[0]
    text = re.sub(r"\s+", " ", text).strip(" -:|.,;()[]")
    return text[:100]


def _extract_heading_before(text: str, pos: int) -> str:
    prefix = text[max(0, pos - 240) : pos]
    lines = [ln.strip() for ln in prefix.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("#") or len(ln) <= 90:
            cleaned = re.sub(r"^[#*\-\s]+", "", ln).strip()
            if cleaned and not cleaned.startswith("|"):
                return cleaned[:90]
    return ""


def _extract_ordered_entities(text: str, *, turn_index: int, list_id: int) -> list[IndexedEntity]:
    """Extract ordered candidate items in EXACT top-to-bottom appearance order."""
    if not text or not text.strip():
        return []
    matches: list[tuple[int, str, str]] = []  # (char_offset, label, raw_body)
    seen_offsets: set[int] = set()

    for pat in (_HEADING_ITEM_RE, _TABLE_ITEM_RE, _OPTION_LINE_RE, _LIST_ITEM_RE):
        for m in pat.finditer(text):
            start = m.start()
            # Avoid double-matching the same line across patterns.
            if any(abs(start - existing) < 4 for existing in seen_offsets):
                continue
            body = str(m.group("body") or "").strip()
            # Skip markdown separator rows like "| --- | --- |".
            if re.fullmatch(r"[\s:|\-]+", body):
                continue
            # Ignore generic table header lines starting with a word + no digit.
            marker = str(m.group("marker") or "").strip().lower().rstrip(".)")
            if pat is _TABLE_ITEM_RE and not re.search(r"^(?:option|idea|direction)?\s*(?:\d+|[a-j])$", marker):
                continue
            # Ignore bare question sentences inside bullet/numbered lists (often closing questions).
            if pat is _LIST_ITEM_RE and body.rstrip().endswith("?") and len(body.split()) <= 20:
                continue
            label = _clean_label(body)
            if len(label) < 3 or _GENERIC_HEADING_SKIP.match(label):
                continue
            # Capture short original snippet around this line for loss-aware recall.
            line_end = text.find("\n", m.end())
            if line_end == -1:
                line_end = len(text)
            snippet = re.sub(r"\s+", " ", text[start : min(len(text), line_end + 180)]).strip()[:240]
            seen_offsets.add(start)
            matches.append((start, label, snippet))

    # Strict document appearance order guarantees ordinal accuracy ("first one" == #1).
    matches.sort(key=lambda item: item[0])

    # Deduplicate consecutive/repeated identical labels (e.g. table + summary prose).
    entities: list[IndexedEntity] = []
    seen_labels: set[str] = set()
    for _offset, label, snippet in matches:
        key = label.lower()
        if key in seen_labels:
            continue
        seen_labels.add(key)
        entities.append(
            IndexedEntity(
                ordinal=len(entities) + 1,
                label=label,
                snippet=snippet,
                turn_index=turn_index,
                list_id=list_id,
            )
        )
        if len(entities) >= 15:
            break
    return entities


def _match_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        if tok not in _STOP_MATCH_TOKENS
    }


def _extract_constraints_across_history(
    messages: list[dict[str, str]],
    current_message: str,
) -> tuple[list[str], str | None, str | None]:
    """Accumulate constraints across ALL user turns (even older than -12); latest wins."""
    budget: str | None = None
    timeline: str | None = None
    constraints: list[str] = []
    seen: set[str] = set()

    money_budget_re = re.compile(
        r"(?:₹|\$|€|£|rs\.?|inr|usd|eur|gbp)\s*\d[\d,]*(?:\.\d+)?(?:\s+[a-z-]{2,18}){0,2}\s+budget\b",
        re.I,
    )
    timeline_re = re.compile(
        r"(?:\btimeline(?:\s+is|\s*:)?\s+|,\s*|\band\s+|\bhave\s+|\bonly\s+|\bwithin\s+|\bin\s+)"
        r"(?P<n>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
        r"\s*[- ]?\s*(?P<u>days?|weeks?|months?)\b",
        re.I,
    )
    user_turns = [
        str(m.get("content") or "").strip()
        for m in messages
        if (m.get("role") or "") == "user" and str(m.get("content") or "").strip()
    ]
    if current_message.strip():
        user_turns.append(current_message.strip())

    for turn in user_turns:
        intent = parse_research_intent(turn)
        if intent.budget:
            budget = intent.budget
        else:
            mb = money_budget_re.search(turn)
            if mb:
                budget = mb.group(0).strip()
        if intent.timeline and intent.timeline != "requested":
            timeline = intent.timeline
        else:
            tm = timeline_re.search(turn)
            if tm:
                n_raw = tm.group("n").lower()
                u_raw = tm.group("u").lower().rstrip("s")
                timeline = f"{n_raw} {u_raw if n_raw in ('1', 'one') else u_raw + 's'}"
        for c in intent.technical_constraints:
            ck = c.lower().strip()
            if ck and ck not in seen and ck not in ("budget", "zero budget"):
                seen.add(ck)
                constraints.append(c)

    summary: list[str] = []
    if budget:
        summary.append(f"budget: {budget}")
    if timeline:
        summary.append(f"timeline: {timeline}")
    summary.extend(constraints[:8])
    return summary, budget, timeline


def build_conversation_memory(
    messages: list[dict[str, str]] | None,
    current_message: str,
    *,
    recent_window: int = 12,
) -> ConversationMemory:
    """Build a complete, ordered memory index over ALL persisted messages."""
    msgs = [
        {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
        for m in (messages or [])
        if str(m.get("content") or "").strip()
    ]
    # Retain explicit cross-conversation constraints, but isolate scientific
    # entities and older-turn recovery to the current user-established topic.
    from .topic_scope import active_topic_history
    retained, budget, timeline = _extract_constraints_across_history(msgs, current_message)
    msgs, _, _ = active_topic_history(msgs, current_message)
    total = len(msgs)
    candidate_lists: list[CandidateList] = []
    list_id = 0

    for idx, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        entities = _extract_ordered_entities(m["content"], turn_index=idx, list_id=list_id + 1)
        # Treat as a candidate list when >= 2 distinct ordered items appear.
        if len(entities) >= 2:
            list_id += 1
            heading = _extract_heading_before(m["content"], 0)
            for ent in entities:
                ent.list_id = list_id
            candidate_lists.append(
                CandidateList(
                    list_id=list_id,
                    turn_index=idx,
                    role="assistant",
                    items=entities,
                    heading=heading,
                )
            )

    # Loss-aware historical turn recovery for messages older than the recent window.
    dropped_count = max(0, total - recent_window)
    relevant_older: list[dict[str, Any]] = []
    if dropped_count > 0:
        query_tokens = _match_tokens(current_message)
        for idx, m in enumerate(msgs[:dropped_count]):
            t_tokens = _match_tokens(m["content"])
            overlap = len(query_tokens & t_tokens)
            # Recover older turns that share substantive terms OR contain a candidate list.
            has_list = any(cl.turn_index == idx for cl in candidate_lists)
            if overlap >= 2 or has_list:
                relevant_older.append(
                    {
                        "turn_index": idx,
                        "role": m["role"],
                        "content": m["content"][:1600],
                        "reason": "candidate_list" if has_list else f"lexical_overlap={overlap}",
                    }
                )
        # Cap recovered older turns to keep prompt compact & quota-safe.
        relevant_older = relevant_older[-4:]

    return ConversationMemory(
        total_turns=total,
        candidate_lists=candidate_lists,
        retained_constraints=retained,
        retained_budget=budget,
        retained_timeline=timeline,
        relevant_older_turns=relevant_older,
        dropped_turn_count=dropped_count,
    )


def _detect_operation(msg: str) -> OperationType:
    if re.search(
        r"\b(?:switch|change|move|pivot)\s+(?:completely\s+)?(?:(?:my|the)\s+)?(?:(?:research|project)\s+)?topic\s+to\b"
        r"|\bswitch\s+completely\s+to\b"
        r"|\bforget\s+(?:all\s+(?:\d+\s+)?)?(?:(?:the|my|these|those)\s+)?(?:previous|old|earlier)\b",
        msg,
        re.I,
    ):
        return "topic_change"
    if re.search(r"\b(?:shortlist|narrow\s+down|pick\s+(?:the\s+)?(?:best|top|\d+|one|two|three)|select\s+from)\b", msg, re.I):
        return "shortlist"
    if re.search(r"\b(?:rank|order|prioritize|score)\s+(?:them|these|those|the\s+|all)\b", msg, re.I):
        return "rank"
    if re.search(r"\bcompare\b", msg, re.I):
        return "compare"
    if re.search(r"\b(?:refine|deepen|expand|elaborate|go\s+deeper|more\s+details?\s+on|focus\s+on)\b", msg, re.I):
        return "refine"
    if re.search(r"\b(?:implement|build|deploy|roadmap|execution\s+plan)\b", msg, re.I):
        return "implement"
    if re.search(r"\b(?:actually|correction|i\s+meant|instead\s+of)\b", msg, re.I):
        return "correct"
    if re.search(r"\b(?:choose|select|pick|take)\s+(?:the\s+)?(?:first|second|third|fourth|fifth|last|option|idea|direction|#|\d+)\b", msg, re.I):
        return "select"
    return "none"


def resolve_references(
    current_message: str,
    memory: ConversationMemory,
) -> ReferenceResolution:
    """Resolve ordinal, relative, list-level, and semantic references against full memory."""
    msg = (current_message or "").strip()
    op = _detect_operation(msg)
    if op == "topic_change" or not memory.candidate_lists:
        return ReferenceResolution(resolved=False, operation=op)

    low = msg.lower()

    # 1. Choose target candidate list (earliest/original vs latest vs count-matched).
    wants_original = bool(re.search(r"\b(?:original(?:ly)?|earlier|first\s+list|initial)\b", low))
    target_list: CandidateList | None = None

    # Check explicit count match (e.g. "the nine IoT research directions").
    count_match = re.search(r"\b(?P<n>\d+|two|three|four|five|six|seven|eight|nine|ten)\s+(?:original\s+|previous\s+)?(?:[a-z0-9-]+\s+){0,3}(?:ideas?|directions?|options?|projects?|items?)\b", low)
    if count_match:
        raw_n = count_match.group("n")
        want_n = int(raw_n) if raw_n.isdigit() else _NUMBER_WORDS.get(raw_n, 0)
        matching_lists = [cl for cl in memory.candidate_lists if len(cl.items) == want_n]
        if matching_lists:
            target_list = matching_lists[0] if wants_original else matching_lists[-1]

    if target_list is None:
        if wants_original:
            target_list = memory.candidate_lists[0]
        else:
            target_list = memory.candidate_lists[-1]

    # 2. Check explicit ordinal / letter / #N / "last one" references.
    ordinals: list[int] = []
    if re.search(r"\b(?:last\s+one|final\s+one|the\s+last)\b", low):
        ordinals.append(len(target_list.items))
    for m in re.finditer(r"\b(?:option|idea|direction|item|number|#)\s*([a-j]|10|[1-9])\b", low):
        tok = m.group(1)
        idx = int(tok) if tok.isdigit() else _ORDINAL_WORDS.get(tok, 0)
        if 1 <= idx <= len(target_list.items) and idx not in ordinals:
            ordinals.append(idx)
    for m in re.finditer(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th)\b(?:\s+one|\s+idea|\s+option|\s+direction)?", low):
        # Skip "first list" which selects the list, not item #1.
        tail = low[m.end() : m.end() + 8]
        if tail.startswith(" list"):
            continue
        idx = _ORDINAL_WORDS.get(m.group(1), 0)
        if 1 <= idx <= len(target_list.items) and idx not in ordinals:
            ordinals.append(idx)

    # Check explicit "all of them" / "all nine" / shortlist / rank operations.
    wants_whole_list = bool(
        re.search(r"\b(?:all\s+(?:of\s+them|nine|eight|seven|six|five|four|three|\d+)|shortlist|rank)\b", low)
        or (not ordinals and re.search(r"\bfrom\s+(?:the|those|these|your)\s+(?:previous|original|above)\b", low))
    )

    if ordinals:
        resolved_items = [target_list.items[i - 1] for i in ordinals]
        return ReferenceResolution(
            resolved=True,
            ambiguous=False,
            operation=op if op != "none" else "select",
            target_list_id=target_list.list_id,
            resolved_entities=resolved_items,
            resolution_note=(
                f"Resolved ordinal reference(s) {ordinals} against candidate list #{target_list.list_id} "
                f"(turn {target_list.turn_index + 1}, {len(target_list.items)} items)."
            ),
        )

    if wants_whole_list and target_list.items:
        return ReferenceResolution(
            resolved=True,
            ambiguous=False,
            operation=op if op != "none" else "shortlist",
            target_list_id=target_list.list_id,
            resolved_entities=list(target_list.items),
            resolution_note=(
                f"Locked full candidate list #{target_list.list_id} "
                f"(turn {target_list.turn_index + 1}, {len(target_list.items)} items)."
            ),
        )

    # 3. Semantic / lexical match against ALL candidate lists (finds indirect references like "the autoscaling idea").
    msg_tokens = _match_tokens(msg)
    if msg_tokens:
        scored: list[tuple[int, int, IndexedEntity]] = []
        for cl in memory.candidate_lists:
            for item in cl.items:
                label_tokens = _match_tokens(item.label)
                hits = len(msg_tokens & label_tokens)
                if hits >= 2 or (hits == 1 and (len(label_tokens) <= 2 or len(msg_tokens) <= 2)):
                    scored.append((hits, cl.turn_index, item))
        if scored:
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            top_score = scored[0][0]
            top_items = [x[2] for x in scored if x[0] == top_score]
            if len(top_items) == 1:
                ent = top_items[0]
                return ReferenceResolution(
                    resolved=True,
                    ambiguous=False,
                    operation=op if op != "none" else "refine",
                    target_list_id=ent.list_id,
                    resolved_entities=[ent],
                    resolution_note=f"Resolved semantic reference to '{ent.label}' (list #{ent.list_id}, #{ent.ordinal}).",
                )
            # If multiple distinct items tie equally, report ambiguity honestly.
            distinct_labels = {x.label.lower() for x in top_items}
            if len(distinct_labels) > 1 and op in ("select", "refine", "implement"):
                choices = ", ".join(f"'{x.label}' (#{x.ordinal})" for x in top_items[:3])
                return ReferenceResolution(
                    resolved=False,
                    ambiguous=True,
                    operation=op,
                    resolved_entities=top_items[:3],
                    clarification_question=f"Which of these did you mean: {choices}?",
                    resolution_note="Multiple prior candidates matched equally; clarification needed.",
                )

    return ReferenceResolution(resolved=False, operation=op)


def format_conversation_memory_for_prompt(
    memory: ConversationMemory,
    resolution: ReferenceResolution,
) -> str:
    """Compact, loss-aware conversation memory block for prompt grounding."""
    parts: list[str] = []

    if memory.dropped_turn_count > 0:
        parts.append(
            f"CONVERSATION HISTORY NOTE: {memory.total_turns} total turn(s) in session "
            f"({memory.dropped_turn_count} older turn(s) summarized/indexed below)."
        )

    if memory.retained_constraints:
        parts.append(
            "RETAINED CONSTRAINTS & DECISIONS (from full conversation): "
            + "; ".join(memory.retained_constraints)
        )

    if resolution.resolved and resolution.resolved_entities:
        lines = [
            f"RESOLVED REFERENCE (operation={resolution.operation}): {resolution.resolution_note}",
            "Preserve EXACT ordinal identity and names — do NOT substitute unrelated ideas or ask the user to repeat this list:",
        ]
        for ent in resolution.resolved_entities[:15]:
            lines.append(f"  {ent.ordinal}. {ent.label}")
        parts.append("\n".join(lines))
    elif resolution.ambiguous and resolution.clarification_question:
        parts.append(
            f"AMBIGUOUS REFERENCE: {resolution.clarification_question} "
            "Ask this concise clarification rather than guessing."
        )

    if memory.relevant_older_turns:
        rec_lines = ["RECOVERED OLDER CONTEXT (from earlier turns outside the recent window):"]
        for t in memory.relevant_older_turns:
            rec_lines.append(f"  [Turn {t['turn_index'] + 1} {t['role'].upper()}]: {t['content'][:800]}")
        parts.append("\n".join(rec_lines))

    return "\n\n".join(parts)
