import json
from datetime import date
import tempfile
from pathlib import Path
import unittest
import copy
from training import published_corpus_intake as p

ASOF=date(2026,12,28)
def record(doi="10.1234/paper",title="An empirical inquiry about published paper methodology"):
    return {"DOI":doi,"type":"journal-article","title":[title],"published":{"date-parts":[[2020,1,1]]},
            "container-title":["Example Venue"],"author":[{"given":"A","family":"Researcher"}],
            "license":[{"content-version":"vor","URL":"https://creativecommons.org/licenses/by/4.0/",
                       "start":{"date-parts":[[2020,1,1]]},"delay-in-days":0}],
            "abstract":"<jats:p>"+("This is synthetic testing text made solely to validate the metadata parser. "*3)+"</jats:p>"}
def accepted(item=None):
    return p.inspect_record(item or record(),"computer_science","query",ASOF,set(),set())
class Tests(unittest.TestCase):
    def test_doi_normalization(self):
        self.assertEqual(p.doi_key(" HTTPS://DOI.ORG/10.1234/ABC "), "10.1234/abc")
        self.assertIsNone(p.doi_key("https://example.com/10.1234/ABC"))
        self.assertIsNone(p.doi_key("10.1234/ABC?token=x"))
    def test_notice(self):
        with self.assertRaisesRegex(ValueError,"notice"): accepted(record(title="Retraction: A published paper"))
    def test_nonresearch_catalog_items(self):
        for title in ("Preface to the Special Issue on research methods",
                      "Acknowledgment to Reviewers of Example Journal",
                      "Guest Editorial: science and methodology", "Special Issue on Quantum Optics"):
            with self.assertRaisesRegex(ValueError,"notice"): accepted(record(title=title))
        old=accepted();old["title"]="Acknowledgment to Reviewers of Example Journal"
        out,rejected,_=p.choose([old],[],1,1,"salt",True)
        self.assertEqual(out,[]);self.assertEqual(rejected[0]["reason"],"notice_or_editorial_family")
    def test_preprint_type(self):
        r=record();r["type"]="posted-content"
        with self.assertRaisesRegex(ValueError,"article_type"): accepted(r)
    def test_future(self):
        r=record();r["published"]={"date-parts":[[2027,1,1]]}
        with self.assertRaisesRegex(ValueError,"publication"): accepted(r)
    def test_partial_date_future(self):
        r=record();r["published"]={"date-parts":[[2027]]}
        with self.assertRaisesRegex(ValueError,"publication"): accepted(r)
    def test_license_requires_vor(self):
        r=record();r["license"][0]["content-version"]="tdm"
        with self.assertRaisesRegex(ValueError,"missing_vor"): accepted(r)
    def test_license_effective(self):
        r=record();r["license"][0]["start"]={"date-parts":[[2027,1,1]]}
        with self.assertRaisesRegex(ValueError,"license_not_effective"): accepted(r)
    def test_license_conflict(self):
        r=record();r["license"].append({**r["license"][0],"URL":"https://creativecommons.org/licenses/by-nc/4.0/"})
        with self.assertRaisesRegex(ValueError,"conflicting"): accepted(r)
    def test_unsupported_license(self):
        r=record();r["license"][0]["URL"]="https://creativecommons.org/licenses/by-nc/4.0/"
        with self.assertRaisesRegex(ValueError,"unsupported"): accepted(r)
    def test_crossref_update(self):
        for field in ("updated-by","update-to"):
            r=record();r[field]=[{"DOI":"10.1234/notice"}]
            with self.assertRaisesRegex(ValueError,"crossref_update"): accepted(r)
    def test_rw_exact_doi_and_title(self):
        for doi,title in [({"10.1234/paper"},set()),(set(),{p.normalize(record()["title"][0])})]:
            with self.assertRaisesRegex(ValueError,"retraction_watch_match"):
                p.inspect_record(record(),"computer_science","query",ASOF,doi,title)
    def test_related_doi_matches_retraction(self):
        r=record();r["relation"]={"has-preprint":[{"id-type":"doi","id":"10.1234/retracted"}]}
        with self.assertRaisesRegex(ValueError,"retraction_watch_match"):
            p.inspect_record(r,"computer_science","q",ASOF,{"10.1234/retracted"},set())
    def test_abstract_plain(self):
        self.assertIsNone(p.abstract_plain("<script>"+("long data "*50)+"</script>"))
        a=accepted()
        self.assertFalse("<jats:" in a["abstract_plain"])
        self.assertEqual(a["abstract_sha256"],p.digest(a["abstract_plain"].encode()))
        self.assertEqual(a["status"],"quarantined_candidate")
    def test_rw_rejects_truncated(self):
        with self.assertRaisesRegex(ValueError,"incomplete"):
            p.rw_index(b"Record ID,Title,OriginalPaperDOI,RetractionDOI\n1,t,10.1234/1,10.1234/2\n")
    def test_candidate_family_transitive_and_history(self):
        a=accepted(record("10.1234/aa","Research title about freshwater deep-sea monitoring technology"))
        b=accepted(record("10.1234/bb","Research title about historical archaeology and sculpture"))
        c=accepted(record("10.1234/cc","Public sector worker risk patterns and social behavior"))
        b["family_aliases"].append(a["doi"]);c["family_aliases"].append(b["doi"])
        h={"doi":c["doi"],"family_aliases":[c["doi"]],"title":c["title"]}
        chosen,rejected,_=p.choose([a,b,c],[h],1,1,"salt",True)
        self.assertEqual(chosen,[]);self.assertEqual(len(rejected),3)
    def test_candidate_near_title_dedup(self):
        a=accepted(record("10.1234/a","A large empirical study of efficient sustainable green energy generation"))
        b=accepted(record("10.1234/b","A large empirical study of efficient sustainable green energy generation techniques"))
        chosen,rejected,_=p.choose([a,b],[],1,1,"salt",True)
        self.assertEqual(len(chosen),1);self.assertEqual(len(rejected),1)
        self.assertEqual(set(chosen[0]["family_aliases"]),{a["doi"],b["doi"]})
    def test_history_missing_unassigned(self):
        _,_,blockers=p.history_load(None);self.assertTrue(blockers)
        out,_,_=p.choose([accepted()],[],1,1,"salt",False)
        self.assertEqual(out[0]["role"],"unassigned_history_unverified")
        self.assertEqual(out[0]["proposed_role"],"eval_reserved")
    def test_history_incomplete(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"history.json"
            path.write_text(json.dumps({"artifacts":[{"id":"v01_sft","artifact_sha256":"f"*64,"records":[{"doi":"10.1234/a","title":"a"}],"declared_complete":True}]}))
            rows,proof,blockers=p.history_load(path)
            self.assertEqual(rows[0]["doi"],"10.1234/a");self.assertIn("v01_sft",proof);self.assertIn("missing_artifact:v03_train",blockers)
    def test_history_title_without_doi_is_still_excluded(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"history.json"
            path.write_text(json.dumps({"artifacts":[{"id":"legacy_titles","artifact_sha256":"f"*64,"records":[{"doi":None,"title":record()["title"][0]}],"declared_complete":False}]}))
            rows,_,blockers=p.history_load(path)
            self.assertIn("history_doi_missing:legacy_titles",blockers)
            out,rejected,_=p.choose([accepted()],rows,1,1,"salt",False)
            self.assertEqual(out,[]);self.assertEqual(rejected[0]["reason"],"historical_family_overlap")
    def test_historic_doi_without_title_is_still_excluded(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"history.json"
            path.write_text(json.dumps({"artifacts":[{"id":"v01_sft","artifact_sha256":"f"*64,"records":[{"doi":"10.1234/paper","title":None}],"declared_complete":False}]}))
            rows,proof,blockers=p.history_load(path)
            self.assertIn("history_title_missing:v01_sft",blockers)
            out,rejected,_=p.choose([accepted()],rows,1,1,"salt",False)
            self.assertEqual(out,[]);self.assertEqual(rejected[0]["reason"],"historical_family_overlap")
    def test_offline_pool_hash_and_no_training_release(self):
        with tempfile.TemporaryDirectory() as t:
            base=Path(t); pool=base/"pool.json"; out=base/"out.json"; inv=base/"inv.json"
            pool.write_text(json.dumps({"schema":"researchflow-published-candidates-v1","as_of":"2026-12-28",
                "status":"quarantined","training_eligible":False,"screened_candidate_pool":[accepted()],
                "retraction_watch":{},"receipts":[],"rejected_screen":[],"discovery_errors":[],"discovery_complete":True}))
            args=["--from-pool",str(pool),"--out",str(out),"--inventory-out",str(inv),"--salt","test","--pool-sha256"]
            with self.assertRaisesRegex(ValueError,"pool_hash_mismatch"): p.main(args+["f"*64])
            p.main(args+[p.digest(pool.read_bytes())])
            self.assertFalse(json.loads(out.read_text())["training_eligible"])
            self.assertEqual(json.loads(inv.read_text())["records"][0]["role"],"unassigned_history_unverified")
    def test_freeze_eval_first_and_disjoint(self):
        a=accepted(record("10.1234/a","A novel method for studying older people's learning needs"))
        b=accepted(record("10.1234/b","Observations on flora and fauna in the desert"))
        out,_,counts=p.choose([a,b],[],1,1,"salt",True)
        self.assertEqual(set(x["role"] for x in out),{"eval_reserved","train_proposed"})
        self.assertEqual(counts["computer_science"],{"train_proposed":1,"eval_reserved":1})
        self.assertEqual(out,p.choose([b,a],[],1,1,"salt",True)[0])
    def test_reject_output_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"private.json"
            p.write_private(path,{"secret":"fixture"})
            self.assertEqual(path.stat().st_mode&0o777,0o600)
            with self.assertRaisesRegex(ValueError,"already_exists"): p.write_private(path,{})
    def test_error_does_not_retry(self):
        class Fail:
            def __init__(self):self.n=0
            def get(self,url,params):
                self.n+=1
                raise p.HTTPError(url,429,"rate-limited",{},None)
        f=Fail();a,r,e,done=p.discover(f,rows=1,as_of=ASOF,rw_dois=set(),rw_titles=set())
        self.assertFalse(done);self.assertEqual(f.n,1);self.assertEqual(len(e),1)
if __name__=="__main__": unittest.main()
