"""Explicit topic epochs, independent of research domain vocabulary."""
from __future__ import annotations
import re

TOPIC_RESET = re.compile(
    r"\b(?:switch|change|move|pivot)\s+(?:my |the )?(?:research |project )?topic\s+to\b"
    r"|\bnew (?:research |project )?topic\s*:"
    r"|\bforget (?:the |my )?(?:previous|old|earlier) (?:topic|project|idea)\b"
    r"|\bcompletely different (?:topic|idea|project)\b"
    r"|\bswitch\s+completely\s+to\b", re.I
)


def active_topic_history(messages, current_message: str = ""):
    """Return (active turns, last reset seed, changed_now).

    Only user turns may establish an epoch; assistant prose cannot reset one.
    Preserve the new epoch on all future turns, not just the next two.
    """
    if TOPIC_RESET.search(current_message or ""):
        return [], current_message, True
    msgs = list(messages or [])
    for index in range(len(msgs)-1, -1, -1):
        m = msgs[index]
        if m.get("role") == "user" and TOPIC_RESET.search(str(m.get("content") or "")):
            return msgs[index:], str(m.get("content") or ""), False
    return msgs, "", False
