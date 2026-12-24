"""C.2: limited live probes and real, bundled dataset calculation pilot.

No training. No imports of model libraries. No source or case approval.
Provider smoke checks are independent, public, bounded, and fail closed.
The bundled benchmark pilot is development-only, never a release holdout.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
from importlib import metadata
import io
import json
import os
from pathlib import Path
import sys

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from training import acquire_research as a

LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
# Curator-observed official catalog metadata; not fetched source bytes.
# Archive IDs and original attribution are independently reviewable.
BUNDLED = {
    "iris": {
        "id": "53", "doi": "10.24432/c56c76", "title": "Iris",
        "creator": "R. A. Fisher", "family": "uci-iris-fisher",
        "file": "iris.csv", "rows": 150, "labels": ["setosa", "versicolor", "virginica"],
        "headers": ["sepal_length_cm", "sepal_width_cm", "petal_length_cm", "petal_width_cm"],
        "scope": "scikit-learn corrected copy; two data points differ from the original UCI copy",
    },
    "wine": {
        "id": "109", "doi": "10.24432/c5pc7j", "title": "Wine",
        "creator": "UCI Wine dataset contributors; see original catalog",
        "family": "uci-wine-recognition", "file": "wine_data.csv", "rows": 178,
        "labels": ["class_0", "class_1", "class_2"],
        "headers": ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
                    "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
                    "color_intensity", "hue", "od280_od315", "proline"],
        "scope": "scikit-learn packaged copy, with class IDs last; upstream byte equality unverified",
    },
}

PAPER_DOI = "10.3390/s25226907"
PAPER_PMC = "PMC12656263"


def bundled_record(name, raw, version):
    """Deterministic staging of known package data. No user-supplied arbitrary CSV."""
    spec = BUNDLED[name]
    a.require(0 < len(raw) <= a.MAX_BYTES, "Bundled resource size invalid")
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True))
    a.require(rows and rows[0] == [str(spec["rows"]), str(len(spec["headers"])), *spec["labels"]],
              "Bundled resource header or version schema changed")
    a.require(len(rows)-1 == spec["rows"], "Bundled resource row count mismatch")
    counts = Counter()
    writer_buffer = io.StringIO(newline="")
    writer = csv.writer(writer_buffer, lineterminator="\n")
    writer.writerow([*spec["headers"], "class_code"])
    for row in rows[1:]:
        a.require(len(row) == len(spec["headers"])+1 and
                  row[-1] in {str(i) for i in range(len(spec["labels"]))}, "Unexpected bundled row or class")
        counts[spec["labels"][int(row[-1])]] += 1
        writer.writerow(row)
    staged = writer_buffer.getvalue().encode()
    # Observe original catalog license; do not impersonate UCI API metadata.
    locator = "https://archive.ics.uci.edu/dataset/"+spec["id"]
    meta = {"provider":"uci", "identifier":spec["id"], "title":spec["title"],
            "creator":spec["creator"], "locator":locator, "license":a.rights(LICENSE_URL),
            "license_evidence":LICENSE_URL, "aliases":["uci:"+spec["id"],"doi:"+spec["doi"],
                                                        "sklearn:"+name],
            "metadata_sha256":None, "published_files":[],
            "supplemental_rights":{"type":"official_catalog_observed_not_api_verified",
                                   "source_url":locator,"license_url":LICENSE_URL}}
    record = a.dataset_record(meta,staged,spec["headers"][:8],version="scikit-learn-"+version,
                              family=spec["family"],split="train",curator="assistant-development-pilot",
                              public_non_sensitive=True,file_name=spec["file"])
    # compute_csv explicitly bounds selected columns to eight; process the other
    # columns separately from identical staged bytes and merge exact statistics.
    stats = record["provenance"]["statistics"]
    if len(spec["headers"])>8:
        tail, hashes = a.compute_csv(staged,spec["headers"][8:])
        a.require(hashes==record["provenance"]["row_hashes"] and tail["rows"]==stats["rows"],
                  "Inconsistent staged artifact")
        stats["columns"].update(tail["columns"])
    stats["class_counts"] = dict(sorted(counts.items()))
    stats["dataset_scope"] = spec["scope"] + "; observed packaged rows only"
    prov = record["provenance"]
    prov.update(acquisition_mode="bundled_dataset_development_only", package="scikit-learn",
                package_version=version, package_resource="sklearn/datasets/data/"+spec["file"],
                original_resource_sha256=a.sha(raw), staged_transformation="replace package metadata header; preserve rows and numeric strings",
                source_verification="catalog page observed; upstream API and byte identity not verified",
                fetch_receipts=[], prior_training_overlap="unknown; public benchmark not independent")
    content=json.dumps(stats,ensure_ascii=False,sort_keys=True)
    source={**record["source"],"content":content,"content_sha256":a.sha(content.encode()),
            "rights_basis":"Original UCI catalog states CC BY 4.0; packaged copy only, independent rights review pending; development-only",
            "attribution":spec["creator"]+"; packaged by scikit-learn"}
    record["source"]=a.Source.model_validate(source).model_dump()
    return record


def local_pilot():
    # Inspect installed distribution resource files directly; do not import sklearn.
    dist = metadata.distribution("scikit-learn")
    records=[]
    for key,spec in BUNDLED.items():
        path=dist.locate_file("sklearn/datasets/data/"+spec["file"])
        a.require(path.is_file() and path.stat().st_size<=a.MAX_BYTES,"Missing/oversized bundled resource")
        records.append(bundled_record(key,path.read_bytes(),dist.version))
    return {"records":records,"conflicts":a.audit(records),"review_queue":a.review_queue(records),
            "acquisition_mode":"bundled_dataset_development_only",
            "candidate_training_eligible":False,"release_eligible":False,
            "new_training_cases":0,"independent_evaluation_cases":0}


def probe_provider(provider, fetch):
    if provider=="openalex":
        records=a.discover(fetch,"soil moisture sensor calibration",limit=2,
                           api_key=os.getenv("OPENALEX_API_KEY"))
        a.require(records,"No eligible discovery result")
        return {"stage":"discovery_only","record_count":len(records)}
    if provider=="crossref":
        msg=fetch.json("https://api.crossref.org/works/"+PAPER_DOI)["message"]
        a.require(a.doi_key(msg.get("DOI"))==PAPER_DOI and not msg.get("update-to")
                  and not msg.get("updated-by"),"Identity or update check failed")
        return {"stage":"metadata_only","doi":PAPER_DOI}
    if provider=="europepmc":
        raw=fetch.get("https://www.ebi.ac.uk/europepmc/webservices/rest/"+PAPER_PMC+"/fullTextXML")
        root,license_url,kind=a.parse_article(raw,PAPER_DOI,PAPER_PMC)
        a.require(bool(root.findall("./body//p")),"Article lacks body paragraphs")
        return {"stage":"article_identity_and_license_only","doi":PAPER_DOI,
                "pmcid":PAPER_PMC,"article_license":kind,"license_url":license_url}
    if provider=="uci":
        # Catalog access is distinct from item-level license availability.
        raw=fetch.json("https://archive.ics.uci.edu/api/dataset",{"id":"53"})
        a.require(str(raw["data"].get("uci_id"))=="53","UCI identity mismatch")
        lic=raw["data"].get("license")
        return {"stage":"metadata_only","id":"53","license_field_present":bool(lic)}
    if provider=="zenodo":
        meta=a.dataset_metadata(fetch,"zenodo","15152636")
        a.require(any(f["key"]=="weather_data_asia_2024-03-25_2024-04-16.csv"
                      for f in meta["published_files"]),"Known CSV missing")
        return {"stage":"catalog_license_only","id":"15152636","license":meta["license"]}
    if provider=="kaggle":
        raw=fetch.json("https://www.kaggle.com/api/v1/datasets/list",{"search":"iris"})
        a.require(isinstance(raw,list) and any(isinstance(x,dict) and x.get("ref") for x in raw),
                  "Unexpected Kaggle catalog response")
        return {"stage":"discovery_only","record_count":len(raw)}
    raise ValueError("Unknown provider")


PROVIDERS=("openalex","crossref","europepmc","uci","zenodo","kaggle")


def smoke(fetch_factory=None):
    results={}
    for provider in PROVIDERS:
        fetch=(fetch_factory() if fetch_factory else
               a.Fetcher(client=httpx.Client(timeout=7,follow_redirects=False,trust_env=False),max_requests=1))
        try:
            details=probe_provider(provider,fetch)
            results[provider]={"status":"probe_passed","details":details,"receipts":fetch.receipts}
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError, a.ET.ParseError) as exc:
            # Avoid raw exception details: URLs can contain API keys or private metadata.
            results[provider]={"status":"blocked_or_failed","error_type":type(exc).__name__}
        finally:
            fetch.client.close()
    return {"results":results,"date":date.today().isoformat(),
            "live_probe_pass_count":sum(v["status"]=="probe_passed" for v in results.values()),
            "end_to_end_acquisition_validated":False,"candidate_training_eligible":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["smoke","bundled-pilot"])
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=smoke() if args.mode=="smoke" else local_pilot()
    a.write_new(args.out,result)
    print(json.dumps({"path":str(args.out),"candidate_training_eligible":False,
                      "live_probe_pass_count":result.get("live_probe_pass_count"),
                      "development_records":len(result.get("records",[]))},indent=2))

if __name__=="__main__":
    main()
