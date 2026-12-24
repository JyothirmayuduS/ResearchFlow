"""Check new evaluation text against prior training, without loading a model.

Use --prior-sft / --prior-dpo for the exact files consumed by an earlier run.
--legacy-generated reconstructs the current Stage 5.5 generator only; it
does NOT prove what V0.1 actually consumed. Lexical matches are review flags.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.reviewed_curriculum import Bundle, read_json, norm, sha, _fingerprints


def _target(text: str) -> str:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("output"), dict):
            return str(parsed["output"].get("reply", text))
    except ValueError:
        pass
    return text


def _prompt_fields(text: str):
    # Compare actual task and history, not the shared system/prompt scaffolding.
    if "\nUSER MESSAGE:\n" not in text:
        yield text
        return
    prefix, tail = text.split("\nUSER MESSAGE:\n", 1)
    yield re.split(r"\n\n(?:EXTERNAL LITERATURE|VERIFIED EVIDENCE|EVIDENCE|FEASIBILITY & CONTRIBUTION)", tail, maxsplit=1)[0]
    if "\nRECENT CONVERSATION:\n" in prefix:
        history = prefix.split("\nRECENT CONVERSATION:\n", 1)[1]
        for turn in re.split(r"(?:^|\n)(?:USER|ASSISTANT): ", history):
            if turn.strip() and turn.strip() != "(none relevant)":
                yield turn


def prior_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages") or row.get("prompt")
            if not isinstance(messages, list):
                raise ValueError(f"{path}:{i}: missing prompt/messages")
            ident = str(row.get("id", i))
            fields = []
            for m in messages:
                if m.get("role") == "user":
                    fields.extend(_prompt_fields(m["content"]))
                elif m.get("role") == "assistant":
                    fields.append(_target(m["content"]))
            for key in ("chosen", "rejected"):
                for m in row.get(key, []):
                    fields.append(_target(m["content"]))
            if not fields:
                raise ValueError(f"{path}:{i}: no comparable user/assistant text")
            yield ident, fields


def legacy_rows():
    from training.stage55_corpus import generate_stage55_scenarios
    for row in generate_stage55_scenarios(split="train"):
        yield row["id"], [row["user_message"], row["chosen_reply"], row["rejected_reply"],
                         *(m["content"] for m in row["history"])]


def compare_prior(bundle: Bundle, prior) -> dict:
    # Index only the new eval split, so scanning a large previous corpus does not
    # compare every previous row to every other previous row.
    evidence = {s.id:s for s in bundle.sources}
    entries = []
    exact = defaultdict(set)
    index = defaultdict(list)
    fps = []
    for c in bundle.cases:
        if c.split != "eval":
            continue
        fields = [c.question, c.chosen, c.rejected, *(m.content for m in c.history),
                  *(evidence[s].content for s in c.source_ids)]
        for field in fields:
            ident = len(entries)
            entries.append(c.id)
            exact[norm(field)].add(c.id)
            fp = _fingerprints(field)
            fps.append(fp)
            if len(fp) >= 25:
                for sh in fp:
                    index[sh].append(ident)
    matches = defaultdict(set)
    count = 0
    for ident, fields in prior:
        count += 1
        for field in fields:
            for cid in exact.get(norm(field), ()):
                matches[cid].add((ident, "exact"))
            fp = _fingerprints(field)
            if len(fp) < 25:
                continue
            counts = Counter(j for sh in fp for j in index.get(sh, ()))
            for j, shared in counts.items():
                if shared/(len(fp)+len(fps[j])-shared) >= .82:
                    matches[entries[j]].add((ident, "near"))
    if not count:
        raise ValueError("Prior training corpus is empty")
    return {"prior_rows_scanned":count,
            "eval_cases":len({c.id for c in bundle.cases if c.split=="eval"}),
            "eval_cases_with_matches":len(matches),
            "matches":{cid:[{"prior_id":i,"kind":k} for i,k in sorted(values)] for cid,values in sorted(matches.items())},
            "semantic_independence_proven":False,
            "base_pretraining_overlap_known":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--legacy-generated",action="store_true")
    parser.add_argument("--prior-sft",type=Path)
    parser.add_argument("--prior-dpo",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not args.legacy_generated and not (args.prior_sft or args.prior_dpo):
        parser.error("Provide the prior training file(s) or explicitly choose --legacy-generated")
    bundle=Bundle.model_validate(read_json(args.bundle))
    result={"bundle_sha256":sha(args.bundle.read_bytes()),"scans":[],
            "training_consumption_verified":False}
    if args.legacy_generated:
        result["scans"].append({"source":"reconstructed Stage 5.5 generator",**compare_prior(bundle,legacy_rows())})
    for path in (args.prior_sft,args.prior_dpo):
        if path:
            result["scans"].append({"source":path.name,"sha256":sha(path.read_bytes()),**compare_prior(bundle,prior_rows(path))})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        raise SystemExit("Refusing to overwrite an existing audit report")
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
