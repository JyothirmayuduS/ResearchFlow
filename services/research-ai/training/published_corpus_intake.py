"""Bounded, private published-paper candidate intake; never a training export.

Only explicit current Crossref version-of-record CC-BY/CC0 records with abstracts.
Checks Crossref updates and the independently downloaded Retraction Watch snapshot.
A query bucket is a discovery lead, not an expert-verified discipline classification.
All outputs remain quarantined; historical artifact completeness and review required.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from hashlib import sha256
from functools import lru_cache
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import re
import time
import unicodedata
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError

CROSSREF = "https://api.crossref.org/works"
RW = "https://gitlab.com/crossref/retraction-watch-data/-/raw/main/retraction_watch.csv"
LICENSE = {
    "https://creativecommons.org/licenses/by/4.0": "CC-BY-4.0",
    "https://creativecommons.org/licenses/by/3.0": "CC-BY-3.0",
    "https://creativecommons.org/publicdomain/zero/1.0": "CC0-1.0",
}
DOMAINS = {
    "computer_science": ("computer science machine learning algorithms", "software engineering distributed systems databases"),
    "electronics": ("electronics embedded systems communications sensors", "electrical engineering power electronics robotics"),
    "engineering": ("mechanical civil structural engineering materials", "aerospace industrial engineering manufacturing"),
    "physics_mathematics": ("mathematical modelling applied mathematics physics", "experimental astronomy quantum optics"),
    "chemistry_materials": ("analytical chemistry spectroscopy catalysis", "materials science polymer electrochemistry"),
    "biology": ("molecular biology genetics biotechnology", "cell biology microbiology ecology genomics"),
    "medicine": ("clinical medicine public health epidemiology", "healthcare patient outcomes diagnostic accuracy"),
    "agriculture": ("agricultural crop science soil irrigation", "food science veterinary animal nutrition"),
    "environment": ("environmental science climate ecology biodiversity", "pollution wastewater environmental monitoring"),
    "earth_ocean": ("geoscience earth observation hydrology geology", "oceanography marine geospatial remote sensing"),
    "business_economics": ("economics econometrics finance", "business management organizational performance"),
    "social_education": ("educational psychology learning social sciences", "sociology community psychology social behavior"),
    "humanities": ("history philosophy humanities philology literature", "linguistics language historical research"),
    "law_policy": ("law governance public policy legal institutions", "public administration regulatory policy justice"),
    "arts_design": ("art design architecture architectural heritage", "design studies visual arts aesthetics"),
}
FAMILY_RELATIONS = {
    "has-preprint","is-preprint-of","has-version","is-version-of",
    "has-translation","is-translation-of","is-identical-to","is-variant-form-of",
    "is-manuscript-of","has-manuscript","is-original-form-of",
}
REQUIRED_HISTORY = {
    "v01_sft", "v01_dpo", "v01_heldout",
    "v02_train", "v02_narrow_eval", "v02_paired_300",
    "v03_train", "v03_heldout_348", "v04_train", "v04_new_120",
}
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s<>\"?#]+", re.I)
HASH_RE = re.compile(r"[0-9a-f]{64}")
NOTICE_RE = re.compile(r"^\s*(?:retraction|retracted|withdrawn|withdrawal|corrigendum|erratum|correction|expression of concern|editorial notice|publisher correction|author correction|(?:guest )?editorial|preface|foreword|introduction to (?:the )?special issue|special issue|acknowledg(?:e)?ments? (?:to|of) (?:the )?reviewers?|call for (?:papers|submissions))\b", re.I)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(data):
    return sha256(data).hexdigest()

def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()

def doi_key(value):
    if not isinstance(value, str): return None
    value = value.strip().casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "https://dx.doi.org/", "doi:"):
        if value.startswith(prefix):
            value = value[len(prefix):].strip()
            break
    return value if DOI_RE.fullmatch(value) else None

@lru_cache(maxsize=16000)
def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))

def near_title(a, b):
    a, b = normalize(a), normalize(b)
    if not a or not b: return False
    if a == b: return True
    aa, bb = set(a.split()), set(b.split())
    if min(len(aa), len(bb)) < 5: return False
    overlap = len(aa & bb) / len(aa | bb)
    # A conservative fuzzy title heuristic, not proof of semantic disjointness.
    return overlap >= .82 or (overlap >= .30 and min(len(a),len(b))/max(len(a),len(b)) >= .88 and SequenceMatcher(None, a, b, autojunk=False).ratio() >= .92)

def date_range(meta):
    parts = meta.get("date-parts") if isinstance(meta, dict) else None
    if not isinstance(parts, list) or len(parts)!=1 or not isinstance(parts[0], list):
        return None
    p = parts[0]
    if not 1 <= len(p) <= 3 or not all(type(i) is int for i in p): return None
    try:
        if len(p) == 3:
            d = date(*p)
            return d,d
        if len(p) == 2:
            import calendar
            return date(p[0],p[1],1),date(p[0],p[1],calendar.monthrange(*p)[1])
        return date(p[0],1,1),date(p[0],12,31)
    except (ValueError, OverflowError): return None

def license_key(uri):
    if not isinstance(uri,str): return None
    uri = uri.strip().lower().rstrip("/")
    if uri.startswith("http://creativecommons.org/"):
        uri = "https://" + uri[7:]
    return uri if uri in LICENSE else None

class AbstractParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts=[]
        self.block=False
        self.invalid=False
    def handle_starttag(self, tag, attrs):
        if tag.split(":")[-1] in {"script","style","iframe","object","embed"}: self.invalid=True
        if tag.split(":")[-1] in {"p","title","sec","br","abstract"}: self.parts.append(" ")
    def handle_endtag(self, tag):
        if tag.split(":")[-1] in {"p","title","sec","abstract"}: self.parts.append(" ")
    def handle_data(self, s): self.parts.append(s)
    def unknown_decl(self, d): self.invalid=True
    def handle_decl(self, d): self.invalid=True

def abstract_plain(text):
    if not isinstance(text,str) or len(text)>60_000: return None
    parser=AbstractParser()
    try:
        parser.feed(text); parser.close()
    except Exception: return None
    plain = " ".join("".join(parser.parts).split())
    return plain if not parser.invalid and 100 <= len(plain) <= 20_000 else None

def aliases(item, doi):
    out={doi}
    rel=item.get("relation") or {}
    if not isinstance(rel,dict): raise ValueError("invalid_relation")
    # Ignore reference and supplement relations: not every citation is a family alias.
    for k,rows in rel.items():
        if k not in FAMILY_RELATIONS: continue
        require(isinstance(rows,list), "invalid_family_relation")
        for row in rows:
            require(isinstance(row,dict), "invalid_family_relation")
            if row.get("id-type")=="doi":
                d=doi_key(row.get("id"))
                require(d is not None,"invalid_family_doi")
                out.add(d)
            # A non-DOI explicit family cannot be safely normalized to known DOI inventory.
            else: raise ValueError("unresolved_family_alias")
    return sorted(out)

def inspect_record(item, domain, query, as_of, rw_dois, rw_titles):
    require(isinstance(item,dict), "invalid_record")
    doi=doi_key(item.get("DOI"))
    require(doi is not None,"invalid_doi")
    require(item.get("type") in ("journal-article","proceedings-article"),"not_published_article_type")
    title=item.get("title")
    require(isinstance(title,list) and title and isinstance(title[0],str),"missing_title")
    title=" ".join(title[0].split())
    require(10<=len(title)<=2000 and not NOTICE_RE.search(title),"notice_or_invalid_title")
    require(not item.get("update-to") and not item.get("updated-by"),"crossref_update_or_retraction")
    require(not item.get("subtype") or item.get("subtype") not in ("preprint","posted-content"),"not_vor")
    require(not isinstance(item.get("relation"),dict) or not item["relation"].get("is-preprint-of"),"record_marked_preprint")
    dates=[date_range(item[k]) for k in ("published","published-print","published-online") if k in item]
    require(any(d and d[1]<=as_of and d[0].year>=2015 for d in dates),"publication_date_unconfirmed")
    require(all(d is not None for d in dates),"malformed_publication_date")
    publication=min(d[0] for d in dates if d and d[1]<=as_of)
    journal=item.get("container-title")
    require(isinstance(journal,list) and journal and isinstance(journal[0],str) and journal[0].strip(),"missing_venue")
    # A valid VOR license is required, not just any license on any version.
    licenses=item.get("license")
    require(isinstance(licenses,list),"missing_license")
    vor=[x for x in licenses if isinstance(x,dict) and x.get("content-version")=="vor"]
    require(bool(vor),"missing_vor_license")
    keys={license_key(x.get("URL")) for x in vor}
    require(len(keys)==1 and None not in keys,"conflicting_or_unsupported_vor_license")
    key=next(iter(keys))
    require(all((r:=date_range(x.get("start"))) and r[1]<=as_of
                and type(x.get("delay-in-days")) is int and x["delay-in-days"]>=0 for x in vor),"license_not_effective_or_unknown")
    family_aliases=aliases(item,doi)
    require(not (set(family_aliases)&rw_dois) and normalize(title) not in rw_titles,"retraction_watch_match")
    authors=item.get("author")
    require(isinstance(authors,list) and all(isinstance(a,dict) for a in authors),"missing_authors")
    names=[]
    for a in authors:
        name=" ".join(a[k].strip() for k in ("given","family") if isinstance(a.get(k),str)).strip()
        if not name and isinstance(a.get("name"),str): name=a["name"].strip()
        if name: names.append(name)
    require(bool(names),"missing_attribution")
    abstract=abstract_plain(item.get("abstract"))
    require(abstract is not None,"abstract_missing_or_invalid")
    # No downloading linked full text, no arbitrary HTML execution.
    return {"doi":doi,"title":title,"authors":names,"venue":journal[0].strip(),
        "publication_date_lower":publication.isoformat(),"publication_type":item["type"],
        "license":LICENSE[key],"license_url":key+"/","license_version":"vor","license_receipt":vor,
        "domain_bucket":domain,"query":query,"family_aliases":family_aliases,
        "crossref_query_record_sha256":digest(canonical(item)),"crossref_updates_screen":"no_update_fields_returned",
        "retraction_watch_screen":"no_doi_or_exact_title_match",
        "abstract_plain":abstract,"abstract_sha256":digest(abstract.encode()),
        "status":"quarantined_candidate"}

def rw_index(raw):
    csv.field_size_limit(1024*1024)
    rows=csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    expected={"OriginalPaperDOI","RetractionDOI","Title","Record ID"}
    require(rows.fieldnames is not None and expected<=set(rows.fieldnames),"retraction_snapshot_schema")
    ds,ts=set(),set(); n=0
    for r in rows:
        require(None not in r and None not in r.values(),"truncated_retraction_snapshot")
        n+=1
        for field in ("OriginalPaperDOI","RetractionDOI"):
            if (doi:=doi_key(r[field])):ds.add(doi)
        if t:=normalize(r["Title"]):ts.add(t)
    require(n>=10_000 and len(ds)>=1000,"retraction_snapshot_incomplete")
    return ds,ts,n

def history_load(path):
    if path is None: return [],{},["historical_inventory_not_supplied"]
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=100*1024*1024,
            "history_must_be_bounded_regular_file")
    doc=json.loads(path.read_text())
    require(isinstance(doc,dict) and isinstance(doc.get("artifacts"),list),"invalid_history")
    ids=set(); rows=[]; proof={}; blockers=[]
    for a in doc["artifacts"]:
        require(isinstance(a,dict) and isinstance(a.get("id"),str) and a["id"] not in ids,"duplicate_artifact")
        ids.add(a["id"])
        require(isinstance(a.get("artifact_sha256"),str) and HASH_RE.fullmatch(a["artifact_sha256"]),"missing_artifact_digest")
        records=a.get("records")
        require(isinstance(records,list),"invalid_history_records")
        for r in records:
            require(isinstance(r,dict),"invalid_history_row")
            title=r.get("title")
            require(title is None or isinstance(title,str),"history_title_invalid")
            if not title or not title.strip(): blockers.append("history_title_missing:"+a["id"])
            title=title or ""
            d=doi_key(r.get("doi"))
            require(r.get("doi") is None or d is not None,"history_doi_invalid")
            require(d is not None or title.strip(),"history_doi_or_title_required")
            if d is None: blockers.append("history_doi_missing:"+a["id"])
            alias_list=r.get("family_aliases",[])
            require(isinstance(alias_list,list) and all(doi_key(x) for x in alias_list),"history_alias_invalid")
            rows.append({"doi":d,"title":title,"family_aliases":sorted(({d} if d else set())|{doi_key(x) for x in alias_list}),"artifact":a["id"]})
        proof[a["id"]]={"artifact_sha256":a["artifact_sha256"],"inventory_sha256":digest(canonical(records)),
                          "n":len(records),"declared_complete":a.get("declared_complete") is True}
        if a.get("declared_complete") is not True: blockers.append("incomplete_declared_inventory:"+a["id"])
    blockers.extend("missing_artifact:"+x for x in sorted(REQUIRED_HISTORY-ids))
    # A declaration binds supplied inventory; this tool cannot establish whether it actually exhausts
    # historical training or benchmark sources. Independent verification remains mandatory.
    return rows,proof,blockers

def family_overlap(a,b):
    return bool(set(a["family_aliases"])&set(b["family_aliases"])) or near_title(a["title"],b["title"])

def choose(candidates, historical, train_n, eval_n, salt, complete):
    require(1<=train_n<=100 and 1<=eval_n<=100 and train_n+eval_n<=100,"bad_quota")
    # Union candidate families transitively. A later bridge can link earlier records
    # or make a whole component overlap historical data; reject that entire component.
    parent=list(range(len(candidates)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    for i,a in enumerate(candidates):
        for j in range(i):
            if family_overlap(a,candidates[j]): union(i,j)
    components={}
    for i,c in enumerate(candidates): components.setdefault(find(i),[]).append(c)
    filtered=[];rejected=[];by=Counter()
    for group in components.values():
        # Re-screen the same title gate during offline resplitting; older pilot
        # manifests can contain catalogue items mislabeled as journal articles.
        if any(NOTICE_RE.search(c["title"]) for c in group):
            rejected.extend({"doi":c["doi"],"reason":"notice_or_editorial_family"} for c in group)
            continue
        overlap=next((h for h in historical if any(family_overlap(c,h) for c in group)),None)
        if overlap is not None:
            rejected.extend({"doi":c["doi"],"reason":"historical_family_overlap",
                             "conflict_doi":overlap["doi"]} for c in group)
            continue
        # DOI aliases propagate through all connected candidate records, even discarded variants.
        all_aliases=sorted({a for c in group for a in c["family_aliases"]})
        group.sort(key=lambda c:(digest((salt+"\x00"+c["doi"]+"\x00"+c["domain_bucket"]).encode()),digest(canonical(c))))
        representative={**group[0],"family_aliases":all_aliases}
        filtered.append(representative)
        rejected.extend({"doi":c["doi"],"reason":"candidate_family_overlap",
                         "conflict_doi":representative["doi"]} for c in group[1:])
    # Rank within domain in hash order rather than input order for deterministic split.
    # Frozen split is a proposal only until independent verification of history and topic families.
    selected=[]
    for dom in DOMAINS:
        rows=[x for x in filtered if x["domain_bucket"]==dom]
        rows.sort(key=lambda x:digest((salt+"\x00"+x["doi"]).encode()))
        # Balance publishers/venues using round-robin before selecting. Source identity is still DOI/family.
        groups={}
        for c in rows: groups.setdefault(c["venue"].casefold(),[]).append(c)
        ordered=[]
        while groups:
            for venue in list(groups):
                ordered.append(groups[venue].pop(0))
                if not groups[venue]: del groups[venue]
        # Reserve eval first; train must never consume it.
        for n,c in enumerate(ordered[:eval_n+train_n]):
            role="eval_reserved" if n<eval_n else "train_proposed"
            split_role=role if complete else "unassigned_history_unverified"
            selected.append({**c,"role":split_role,"proposed_role":role,
                             "family_id":"doi-family-"+digest(canonical(c["family_aliases"]))[:20]})
            by[(dom,role)]+=1
    assert all(not family_overlap(a,b) for i,a in enumerate(selected) for b in selected[i+1:])
    return selected,rejected,{dom:{"train_proposed":by[(dom,"train_proposed")],"eval_reserved":by[(dom,"eval_reserved")]} for dom in DOMAINS}

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kw): return None

class Fetch:
    def __init__(self,max_requests=31):
        self.opener=build_opener(NoRedirect())
        self.max_requests=max_requests; self.requests=0; self.last=0; self.receipts=[]
    def get(self,url,params=None,cap=8*1024*1024):
        require(url in (CROSSREF,RW),"endpoint_not_allowlisted")
        require(self.requests<self.max_requests,"request_budget")
        time.sleep(max(0,1.10-(time.monotonic()-self.last)))
        self.requests+=1;self.last=time.monotonic()
        req=Request(url+("?"+urlencode(params) if params else ""),headers={"User-Agent":"ResearchFlow-published-metadata-intake/1.0","Accept":"application/json" if url==CROSSREF else "text/csv"})
        with self.opener.open(req,timeout=60) as resp:
            require(resp.status==200,"non_200")
            raw=resp.read(cap+1)
            require(len(raw)<=cap,"response_over_cap")
        self.receipts.append({"endpoint":url,"parameters":params or {},"sha256":digest(raw),"bytes":len(raw),
                              "accessed_at":datetime.now(timezone.utc).isoformat()})
        return raw

def discover(fetch,*,rows,as_of, rw_dois,rw_titles):
    all_rows=[]; rejected=[]; errors=[]
    for domain,queries in DOMAINS.items():
        for query in queries:
            params={"query.bibliographic":query,"rows":rows,
                    "filter":"type:journal-article,from-pub-date:2015-01-01,until-pub-date:"+as_of.isoformat()+
                             ",license.url:https://creativecommons.org/licenses/by/4.0/,license.version:vor,has-abstract:true"}
            try:
                response=json.loads(fetch.get(CROSSREF,params))
                require(response.get("status")=="ok" and response.get("message-type")=="work-list","unexpected_response")
                items=response["message"]["items"]
                require(isinstance(items,list) and len(items)<=rows,"invalid_work_list")
            except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as e:
                errors.append({"domain":domain,"query":query,"error":str(e)[:200]})
                # No retry or bypass; rate/connection errors stop additional querying.
                if isinstance(e,(HTTPError,URLError,TimeoutError)): return all_rows,rejected,errors,False
                continue
            for item in items:
                try:
                    all_rows.append(inspect_record(item,domain,query,as_of,rw_dois,rw_titles))
                except ValueError as e:
                    rejected.append({"domain":domain,"doi":doi_key(item.get("DOI")) if isinstance(item,dict) else None,
                                     "reason":str(e)})
            print(domain,len(all_rows),"candidate records screened",flush=True)
    return all_rows,rejected,errors,not errors

def write_private(out, payload):
    require(not out.exists(),"output_already_exists")
    fd=os.open(out,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as f: f.write(json.dumps(payload,ensure_ascii=False,indent=2).encode())

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True,help="Private, new metadata+abstract candidate JSON (never commit)")
    p.add_argument("--inventory-out",type=Path,required=True,help="Private DOI/title/alias inventory, no abstracts")
    p.add_argument("--history",type=Path)
    p.add_argument("--from-pool",type=Path,help="Offline resplit of an existing private candidate manifest")
    p.add_argument("--pool-sha256",help="Required exact SHA-256 of --from-pool")
    p.add_argument("--rows",type=int,default=18)
    p.add_argument("--train-per-domain",type=int,default=8)
    p.add_argument("--eval-per-domain",type=int,default=4)
    p.add_argument("--salt",required=True)
    args=p.parse_args(argv)
    require(1<=args.rows<=50,"rows_bound")
    require(1<=len(args.salt)<=100,"salt_bound")
    require(args.out!=args.inventory_out and not args.out.exists() and not args.inventory_out.exists(),"new_outputs_required")
    as_of=datetime.now(timezone.utc).date();fetch=Fetch()
    hist,proof,blockers=history_load(args.history)
    origin=None
    if args.from_pool:
        require(isinstance(args.pool_sha256,str) and HASH_RE.fullmatch(args.pool_sha256),"expected_pool_digest_required")
        require(args.from_pool.is_file() and not args.from_pool.is_symlink() and args.from_pool.stat().st_size<=100*1024*1024,"private_pool_invalid")
        raw=args.from_pool.read_bytes()
        require(digest(raw)==args.pool_sha256,"pool_hash_mismatch")
        previous=json.loads(raw)
        require(previous.get("schema")=="researchflow-published-candidates-v1"
                and previous.get("training_eligible") is False and previous.get("status")=="quarantined","pool_schema")
        candidates=previous["screened_candidate_pool"]
        require(isinstance(candidates,list) and len(candidates)<=1500,"invalid_pool_size")
        for c in candidates:
            require(c["status"]=="quarantined_candidate" and c["domain_bucket"] in DOMAINS
                    and doi_key(c["doi"])==c["doi"] and c["doi"] in c["family_aliases"]
                    and all(doi_key(a)==a for a in c["family_aliases"])
                    and c["license_version"]=="vor" and license_key(c["license_url"]) in LICENSE
                    and digest(c["abstract_plain"].encode())==c["abstract_sha256"],"pool_record_integrity")
        as_of=date.fromisoformat(previous["as_of"])
        rw_receipt=previous["retraction_watch"];fetch.receipts=previous["receipts"]
        reject,errors,finished=previous["rejected_screen"],previous["discovery_errors"],previous["discovery_complete"]
        origin=args.pool_sha256
    else:
        require(args.pool_sha256 is None,"pool_digest_without_input")
        raw=fetch.get(RW,cap=96*1024*1024)
        rwd,rwt,rwn=rw_index(raw)
        rw_receipt={"source":RW,"sha256":digest(raw),"records":rwn,"doi_keys":len(rwd),
                    "method":"no timestamp or dataset coverage guarantees proof of no retraction"}
        del raw
        candidates,reject,errors,finished=discover(fetch,rows=args.rows,as_of=as_of,rw_dois=rwd,rw_titles=rwt)
    if not finished: blockers.append("discovery_incomplete")
    selected,overlap,counts=choose(candidates,hist,args.train_per_domain,args.eval_per_domain,args.salt,not blockers)
    if any(v["train_proposed"]<args.train_per_domain or v["eval_reserved"]<args.eval_per_domain for v in counts.values()):
        blockers.append("domain_quota_shortfall")
    manifest={"schema":"researchflow-published-candidates-v1","as_of":as_of.isoformat(),
              "status":"quarantined","training_eligible":False,"release_eligible":False,
              "blockers":sorted(set(blockers+["independent_source_rights_and_family_review_required",
                "expert_discipline_and_passage_relevance_review_required","history_completeness_must_be_independently_verified"])),
              "discovery_complete":finished,"crossref_records_screened":len(candidates)+len(reject),
              "metadata_screened_candidates_before_overlap":len(candidates),"selected":len(selected),
              "counts":counts,"historical_artifacts":proof,"retraction_watch":rw_receipt,"receipts":fetch.receipts,
              "discovery_errors":errors,"rejected_screen":reject,"rejected_family":overlap,
              "split_salt":args.salt,"source_manifest_sha256":origin,"records":selected,"screened_candidate_pool":candidates}
    # No candidate training/export function exists; proposals must be reviewed first.
    write_private(args.out,manifest)
    inventory={k:manifest[k] for k in ("schema","as_of","status","training_eligible","blockers","counts","historical_artifacts")}
    inventory["source_manifest_sha256"]=digest(args.out.read_bytes())
    inventory["records"]=[{k:c[k] for k in ("doi","title","domain_bucket","family_aliases","family_id","role","proposed_role")} for c in selected]
    inventory["all_screened_candidates"]=[{k:c[k] for k in ("doi","title","domain_bucket","family_aliases")} for c in candidates]
    write_private(args.inventory_out,inventory)
    print(json.dumps({"selected":len(selected),"counts":counts,"blockers":manifest["blockers"],
                      "manifest_sha256":inventory["source_manifest_sha256"],"inventory_sha256":digest(args.inventory_out.read_bytes())},indent=2),flush=True)

if __name__=="__main__": main()
