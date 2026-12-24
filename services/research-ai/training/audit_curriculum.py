"""Reproducible offline audit of the Stage 5.5 generated curriculum.

Counts are lexical/template proxies, not estimates of semantic independence.
Evidence records constructed by the corpus generator are synthetic fixtures,
even when a real-looking DOI is on the fixture allowlist.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from training.stage55_corpus import TRAIN_TOPICS, HELDOUT_TOPICS, generate_stage55_scenarios


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def make_template_normalizer():
    values = {
        value for spec in (*TRAIN_TOPICS, *HELDOUT_TOPICS)
        for value in vars(spec).values() if isinstance(value, str) and len(value) >= 4
    }
    pattern = re.compile("|".join(re.escape(v) for v in sorted(values, key=lambda v: (-len(v), v))), re.I)

    def mask(text: str) -> str:
        text = pattern.sub("<topic-field>", text)
        text = re.sub(r"https?://[^\s`]+", "<url>", text)
        text = re.sub(r"\b10\.\d{4,9}/[^\s`]+", "<doi>", text)
        text = re.sub(r"\d+(?:[.,]\d+)*", "<number>", text)
        return normalize(text)
    return mask


def audit() -> dict:
    train = generate_stage55_scenarios(split="train")
    evaluation = generate_stage55_scenarios(split="eval")
    mask = make_template_normalizer()

    def summarize(rows):
        counts = {}
        for field in ("user_message", "chosen_reply", "rejected_reply"):
            exact = Counter(normalize(r[field]) for r in rows)
            masked = Counter(mask(r[field]) for r in rows)
            counts[field] = {
                "unique_normalized_texts": len(exact),
                "duplicate_rows_beyond_first": len(rows) - len(exact),
                "unique_masked_templates": len(masked),
                "largest_masked_template_group": max(masked.values(), default=0),
            }
        return {
            "rows": len(rows),
            "topic_slugs": len({r["topic_slug"] for r in rows}),
            "categories": dict(Counter(r["category"] for r in rows)),
            "synthetic_evidence_cases": sum(bool(r["evidence"].papers) for r in rows),
            "fields": counts,
        }

    cross = {}
    for field in ("user_message", "chosen_reply", "rejected_reply"):
        train_exact = {normalize(r[field]) for r in train}
        train_masked = {mask(r[field]) for r in train}
        cross[field] = {
            "eval_rows_matching_exact_train_text": sum(normalize(r[field]) in train_exact for r in evaluation),
            "eval_rows_matching_masked_train_template": sum(mask(r[field]) in train_masked for r in evaluation),
        }
    return {
        "provenance": "synthetic template-generated curriculum; not independently reviewed",
        "train": summarize(train),
        "eval": summarize(evaluation),
        "topic_overlap": sorted({r["topic_slug"] for r in train} & {r["topic_slug"] for r in evaluation}),
        "cross_split_overlap": cross,
        "limitations": [
            "Lexical masking is a heuristic, not semantic deduplication.",
            "No real-paper evidence verification or independent human annotation performed.",
            "Synthetic allowlisted paper titles, methods, scores and DOI associations are not factual literature.",
        ],
        "release_eligible": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    args = p.parse_args()
    report = audit()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
