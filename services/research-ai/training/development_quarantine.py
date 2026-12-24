"""Reserve published development probes from future candidate corpora.

A lexical quarantine, not proof of semantic independence or hidden-test access
control. Apply to both splits, all answer roles, histories, and source snapshots.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from training.template_audit import normalize, shape

DATA = Path(__file__).resolve().parent / "curriculum_data"
REQUIRED = "stage562_development_probes.jsonl"
NEAR_THRESHOLD = 0.82


def _tokens(text: str) -> str:
    # Word/letter boundary normalization (including non-Latin combining marks).
    from training.reviewed_curriculum import words
    return " ".join(words(text))


def _fingerprints(text: str) -> set[str]:
    from training.reviewed_curriculum import _fingerprints as fingerprints
    return fingerprints(text)


def load_reserved(directory: Path = DATA) -> tuple[list[dict], dict]:
    """Load every committed development probe packet; fail closed if missing."""
    paths = sorted(directory.glob("*_development_probes.jsonl"))
    if not any(p.name == REQUIRED for p in paths):
        raise ValueError("Required development probe registry missing")
    probes = []
    files = {}
    ids = set()
    # Use a strict decoder for JSONL as well as bundle JSON.
    def strict_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate key in reserved probe registry")
            result[key] = value
        return result
    for path in paths:
        raw = path.read_bytes()
        files[path.name] = hashlib.sha256(raw).hexdigest()
        count = 0
        for line in raw.splitlines():
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=strict_pairs)
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                    or not row["id"].strip() or row["id"] in ids
                    or row.get("provenance") != "assistant_authored_development"
                    or not isinstance(row.get("user_message"), str)
                    or len(_tokens(row["user_message"]).split()) < 12):
                raise ValueError("Invalid, duplicate or too-short reserved probe")
            ids.add(row["id"])
            probes.append(row)
            count += 1
        if not count:
            raise ValueError("Empty reserved probe registry")
    return probes, files


def audit_reserved(cases, sources, *, directory: Path = DATA) -> dict:
    probes, files = load_reserved(directory)
    index = [(p["id"], normalize(p["user_message"]), _tokens(shape(p["user_message"])),
              _fingerprints(p["user_message"])) for p in probes]
    matches = []

    def check(ident, split, field, value):
        normalized = normalize(value)
        masked = _tokens(shape(value))
        fp = _fingerprints(value)
        for pid, exact, template, pfp in index:
            if normalized == exact:
                kind = "exact"
            elif masked == template:
                kind = "masked"
            elif (" " + template + " ") in (" " + masked + " "):
                kind = "embedded_masked"
            elif len(fp) >= 25 and len(pfp) >= 25 and len(fp & pfp) / len(fp | pfp) >= NEAR_THRESHOLD:
                kind = "near"
            else:
                continue
            matches.append({"probe_id":pid, "case_id":ident, "split":split,
                            "field":field, "kind":kind})

    for c in cases:
        for field in ("question", "chosen", "rejected"):
            check(c.id, c.split, field, getattr(c, field))
        for i, m in enumerate(c.history):
            check(c.id, c.split, f"history_{i}", m.content)
        for sid in c.source_ids:
            check(c.id, c.split, "source:" + sid, sources[sid].content)
    return {"registry_sha256":files, "reserved_probes":len(probes),
            "matches":matches[:100], "match_count":len(matches),
            "affected_case_count":len({m["case_id"] for m in matches}),
            "semantic_independence_proven":False}
