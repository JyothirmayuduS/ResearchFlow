"""Content-bound repetition audit for actual JSONL exports and reviewed cases.

Lexical shape is a conservative template proxy, not semantic deduplication.
No case text is included in the summary; hashes are not anonymization.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import ceil
from pathlib import Path
import re
import unicodedata

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())

def shape(text):
    text=normalize(text)
    text=re.sub(r"https?://[^\s)]+|\b10\.\d{4,9}/[^\s)]+"," <locator> ",text)
    text=re.sub(r"`[^`\n]+`"," <literal> ",text)
    text=re.sub(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*"," <number> ",text)
    return " ".join(text.split())

def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()

def long_shape(text):
    # Very short conventional responses do not have adequate shape information.
    return shape(text) if len(re.findall(r"\w+",normalize(text)))>=12 else None

def aggregate(values):
    exact=Counter(normalize(v) for _,v in values)
    masked=Counter(shape(v) for _,v in values)
    n=len(values)
    return {"rows":n,"unique_normalized":len(exact),"duplicates_beyond_first":n-len(exact),
            "unique_masked":len(masked),"largest_masked_group":max(masked.values(),default=0),
            "top_masked_groups":[{"sha256":fingerprint(k),"rows":v} for k,v in masked.most_common(5)]}

def reviewed_shape_audit(cases):
    """Provisional diversity gate; detect copied shapes even with distinct IDs."""
    index=defaultdict(list)
    counts=Counter(c.split for c in cases)
    for c in cases:
        for field in ("question","chosen","rejected"):
            value=long_shape(getattr(c,field))
            if value:
                index[(field,value)].append((c.id,c.split))
    conflicts=[]
    combined=defaultdict(list)
    for (field,value),members in index.items():
        combined[value].extend((ident,split,field) for ident,split in members)
    for (field,value),members in sorted(index.items()):
        split=Counter(s for _,s in members)
        cross=len(split)>1
        concentrated=any(n>max(5,ceil(.02*counts[s])) for s,n in split.items())
        if cross or concentrated:
            conflicts.append({"field":field,"shape_sha256":fingerprint(value),
                              "split_counts":dict(split),"case_ids":[i for i,_ in members][:30],
                              "cross_split":cross,"concentrated":concentrated})
    # A chosen target in training must not become a rejected answer (or
    # question) in held-out evaluation just because its field name changed.
    for value,members in sorted(combined.items()):
        train_fields={f for _,s,f in members if s=="train"}
        eval_fields={f for _,s,f in members if s=="eval"}
        if train_fields and eval_fields and train_fields.isdisjoint(eval_fields):
            split=Counter(s for _,s,_ in members)
            conflicts.append({"field":"cross_role","shape_sha256":fingerprint(value),
                              "split_counts":dict(split),"case_ids":sorted({i for i,_,_ in members})[:30],
                              "cross_split":True,"concentrated":False})
    return {"flags":len(conflicts),"cross_split_flags":sum(c["cross_split"] for c in conflicts),
            "concentration_flags":sum(c["concentrated"] for c in conflicts),"examples":conflicts[:50],
            "policy":"long fields only; exact masked shape across splits or >max(5,ceil(2% split)) within split",
            "semantic_independence_proven":False}

def reply_text(text):
    try:
        obj=json.loads(text)
        if isinstance(obj,dict) and isinstance(obj.get("output"),dict) and isinstance(obj["output"].get("reply"),str):
            return obj["output"]["reply"]
    except (TypeError,ValueError):
        pass
    if not isinstance(text,str) or not text.strip():
        raise ValueError("Missing target text")
    return text

def task_text(row,messages):
    if isinstance(row.get("user_message"),str) and row["user_message"].strip():
        return row["user_message"]
    users=[m["content"] for m in messages if m.get("role")=="user"]
    if not users: raise ValueError("Missing user message")
    user=users[-1]
    if "\nUSER MESSAGE:\n" in user:
        user=re.split(r"\n\n(?:EXTERNAL LITERATURE|VERIFIED RELEVANT LITERATURE|VERIFIED EVIDENCE|SUPPLIED LITERATURE SNAPSHOTS|EVIDENCE|FEASIBILITY & CONTRIBUTION|Respond directly to the USER MESSAGE)",user.split("\nUSER MESSAGE:\n",1)[1],maxsplit=1)[0]
        # Legacy user prompts may contain paragraph breaks. Keep this explicit
        # as a heuristic extraction, not a verified reconstruction of old input.
    return user

def read_export(path,kind):
    data=Path(path).read_bytes()
    rows=[]; ids=set()
    for line in data.splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        ident=str(row["id"])
        if not ident or ident in ids: raise ValueError("Empty or repeated ID")
        ids.add(ident)
        messages=row.get("messages") if kind!="dpo" else row.get("prompt")
        if not isinstance(messages,list): raise ValueError("Missing messages/prompt")
        task=task_text(row,messages)
        if kind=="eval":
            if row.get("raw_probe") is True:
                chosen=rejected=None  # reference-free open probes: compare question only
            else:
                chosen=reply_text(row["reference"]); rejected=reply_text(row["negative_example"])
        elif kind=="sft":
            if not messages or messages[-1]["role"]!="assistant": raise ValueError("SFT target missing")
            chosen=reply_text(messages[-1]["content"]); rejected=None
        else:
            chosen=reply_text(row["chosen"][0]["content"]); rejected=reply_text(row["rejected"][0]["content"])
        rows.append((ident,str(row.get("category","unknown")),task,chosen,rejected))
    if not rows: raise ValueError("Empty export")
    return rows,hashlib.sha256(data).hexdigest()

def file_audit(sft,eval_path,dpo=None,*,provenance="provided_file_unverified_consumption"):
    inputs={"sft":(sft,"sft"),"eval":(eval_path,"eval")}
    if dpo: inputs["dpo"]=(dpo,"dpo")
    rows={}; summaries={}
    for label,(path,kind) in inputs.items():
        values,sha=read_export(path,kind);rows[label]=values
        fields={name:aggregate([(r[0],r[i]) for r in values if r[i] is not None])
                for name,i in (("question",2),("chosen",3),("rejected",4)) if any(r[i] is not None for r in values)}
        summaries[label]={"sha256":sha,"rows":len(values),"categories":dict(Counter(r[1] for r in values)),"fields":fields}
    pair_reports={}
    for train_label in ("sft","dpo"):
        if train_label not in rows: continue
        train,ev=rows[train_label],rows["eval"]
        fields={}
        for name,i in (("question",2),("chosen",3),("rejected",4)):
            if not any(r[i] is not None for r in train) or not any(r[i] is not None for r in ev): continue
            exact={normalize(r[i]) for r in train if r[i] is not None}
            masked={shape(r[i]) for r in train if r[i] is not None}
            fields[name]={"eval_exact_matches":sum(normalize(r[i]) in exact for r in ev if r[i] is not None),
                          "eval_masked_matches":sum(shape(r[i]) in masked for r in ev if r[i] is not None)}
        pair_reports[train_label]={"id_overlap":len({r[0] for r in train}&{r[0] for r in ev}),"fields":fields}
    return {"provenance":provenance,"training_consumption_verified":False,"exports":summaries,
            "train_eval_overlap":pair_reports,"semantic_independence_proven":False,"release_eligible":False,
            "limitations":["Masked literals and numbers are lexical proxies; unquoted topic entities may not be masked.",
                           "Legacy task extraction uses recognized prompt section markers; original consumed inputs are not independently established.",
                           "DPO export presence does not prove DPO was run."]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft",required=True); p.add_argument("--eval",required=True);p.add_argument("--dpo")
    p.add_argument("--reconstructed",action="store_true");p.add_argument("--output",required=True)
    a=p.parse_args()
    report=file_audit(a.sft,a.eval,a.dpo,provenance="reconstructed_not_original" if a.reconstructed else "provided_file_unverified_consumption")
    with Path(a.output).open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()
