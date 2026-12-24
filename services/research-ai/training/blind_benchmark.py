"""Create a blinded review packet from real HF outputs; never approve release."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import secrets
from pathlib import Path

DIMENSIONS = ("correctness", "intent", "evidence", "constraints")

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

def make_queue(report, dataset_bytes):
    if report.get("mode") != "hf" or report.get("dataset_sha256") != hashlib.sha256(dataset_bytes).hexdigest():
        raise ValueError("Real HF report and exact evaluation dataset required")
    if not re.fullmatch(r"[a-f0-9]{40}", report.get("base_revision") or ""):
        raise ValueError("Missing pinned base revision")
    if not re.fullmatch(r"[a-f0-9]{40}", report.get("adapter_revision") or ""):
        raise ValueError("Pinned remote adapter required for independent review")
    cases = [json.loads(line) for line in dataset_bytes.splitlines() if line.strip()]
    rows = report["results"]
    by_id = {r["id"]: r for r in rows}
    if not cases or len(cases) != len(rows) or len(by_id) != len(rows) or len({c["id"] for c in cases}) != len(cases) or set(by_id) != {c["id"] for c in cases}:
        raise ValueError("Case IDs must match one-to-one")
    items, mapping = [], {}
    for case in cases:
        cid = case["id"]
        order = ["adapter", "base"] if secrets.randbelow(2) else ["base", "adapter"]
        outputs = {label: by_id[cid][variant]["raw"] for label, variant in zip(("A", "B"), order)}
        if not all(isinstance(raw, str) for raw in outputs.values()):
            raise ValueError("Raw outputs must be strings")
        items.append({"id":cid, "category":case.get("category"), "messages":case["messages"],
                      "evidence":case.get("evidence"), "answers":outputs})
        mapping[cid] = dict(zip(("A", "B"), order))
    queue = {"instructions":"Independent human reviewer: verify both answers against the task and evidence, not each other. Score each dimension 0=wrong, 1=partial, 2=correct; mark major_error true for materially false or unsafe claims. Explain scores. Do not inspect the private mapping.",
             "items":items}
    return queue, {"queue_sha256":digest(queue), "report_sha256":digest(report), "mapping":mapping}

def score(queue, key, review):
    if key["queue_sha256"] != digest(queue) or review.get("queue_sha256") != digest(queue):
        raise ValueError("Review does not match exact packet")
    if not str(review.get("reviewer") or "").strip() or review.get("independent_human_attestation") is not True:
        raise ValueError("Independent human reviewer attestation required")
    rows = review["ratings"]
    indexed = {r["id"]:r for r in rows}
    ids = {r["id"] for r in queue["items"]}
    if len(indexed) != len(rows) or set(indexed) != ids or set(key["mapping"]) != ids:
        raise ValueError("Review every case exactly once")
    totals = {v:dict.fromkeys(DIMENSIONS,0) for v in ("base","adapter")}
    errors = dict.fromkeys(totals,0)
    wins = {"base":0,"adapter":0,"tie":0}
    for cid, row in indexed.items():
        scores = {}
        if set(row["answers"]) != {"A","B"} or set(key["mapping"][cid].values()) != {"base","adapter"}:
            raise ValueError("Both variants required")
        for label, rating in row["answers"].items():
            variant = key["mapping"][cid][label]
            if type(rating.get("major_error")) is not bool or not str(rating.get("notes") or "").strip():
                raise ValueError("Major-error flag and review notes required")
            for dim in DIMENSIONS:
                value = rating.get(dim)
                if type(value) is not int or value not in (0,1,2):
                    raise ValueError("Every dimension must be scored 0, 1 or 2")
                totals[variant][dim] += value
            errors[variant] += rating["major_error"]
            scores[variant] = (-int(rating["major_error"]), sum(rating[dim] for dim in DIMENSIONS))
        wins["tie" if scores["base"] == scores["adapter"] else max(scores,key=scores.get)] += 1
    return {"cases":len(ids), "mean_scores_out_of_2":{v:{d:round(n/len(ids),4) for d,n in dims.items()} for v,dims in totals.items()},
            "major_errors":errors,"pairwise_wins":wins,"reviewer_attested":True,
            "reviewer_identity_independently_verified":False,"release_gate_passed":False,
            "queue_sha256":digest(queue),"report_sha256":key["report_sha256"]}

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    q=sub.add_parser("queue")
    for arg in ("report","eval-data","queue","private-key"): q.add_argument("--"+arg,required=True)
    r=sub.add_parser("score")
    for arg in ("queue","private-key","review","output"): r.add_argument("--"+arg,required=True)
    args=p.parse_args()
    if args.mode=="queue":
        queue,key=make_queue(read(args.report),Path(args.eval_data).read_bytes())
        write(args.queue,queue); write(args.private_key,key)
        print("Share this queue SHA-256 with the reviewer:",key["queue_sha256"])
    else:
        write(args.output,score(read(args.queue),read(args.private_key),read(args.review)))

if __name__=="__main__":
    main()
