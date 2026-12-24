"""Offline protocol and adversarial tests; all providers/attestations here are fixtures."""
import json
import unittest
import httpx
from training import acquire_research as a


DOI="10.1234/example"
OA={"doi":"https://doi.org/"+DOI,"is_retracted":False,"open_access":{"is_oa":True},
    "publication_year":2024,"id":"https://openalex.org/W123"}
CR={"DOI":DOI,"title":["An illustrative test article"],"author":[{"given":"Test","family":"Author"}]}
XML=b'''<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
<article-id pub-id-type="doi">10.1234/example</article-id><article-id pub-id-type="pmc">123</article-id>
<permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0"/></permissions>
</article-meta></front><body><sec><p>The fixture describes a controlled comparison of two methods with a prespecified test procedure.</p></sec></body></article>'''
KAGGLE={"id":"test/dataset","title":"Test dataset","licenses":[{"name":"CC0-1.0"}]}
UCI={"data":{"uci_id":12,"name":"UCI fixture dataset","license":{"url":"https://creativecommons.org/licenses/by/4.0"},"creators":["A"]}}
ZENODO={"id":19,"conceptrecid":18,"metadata":{"access_right":"open","resource_type":{"type":"dataset"},
    "license":{"id":"cc-by-4.0"},"title":"Zenodo fixture dataset","creators":[{"name":"Test Author"}]}}
CSV=("x,y\n"+"".join(f"{i},{i+10}\n" for i in range(1,13))).encode()


def fetch(responses, max_requests=20):
    seen=[]
    def handler(req):
        seen.append(req)
        status, value = responses.pop(0)
        return httpx.Response(status, content=value if isinstance(value,bytes) else json.dumps(value).encode())
    return a.Fetcher(client=httpx.Client(transport=httpx.MockTransport(handler)),delay=0,max_requests=max_requests),seen


def paper(oa=OA,cr=CR,xml=XML):
    f,_=fetch([(200,oa),(200,{"message":cr}),(200,xml)])
    return a.paper_record(f,DOI,"PMC123",split="train",family="paper-study",curator="curator-one")


def dataset(raw=CSV, split="train",family="sample-family",version="v1", identifier="test/dataset"):
    m=a.dataset_metadata(None,"kaggle",identifier,{**KAGGLE,"id":identifier})
    return a.dataset_record(m,raw,["x"],version=version,family=family,split=split,
                            curator="curator-one",public_non_sensitive=True,file_name="sample.csv")


def approve(record):
    r=a.review_queue([record])[0]
    return {**r,"reviewer":"independent-fixture","reviewer_kind":"human","verdict":"approved",
            "reviewed_on":"2026-12-24","notes":"Unit test review declaration only.",
            "checklist":dict.fromkeys(a.CHECKS,True)}


class AcquisitionTests(unittest.TestCase):
    def test_discovery_metadata_only(self):
        f,seen=fetch([(200,{"results":[{**OA,"display_name":"Test"},{**OA,"is_retracted":True}]})])
        result=a.discover(f,"soil sensors",api_key="SECRET")
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]["status"],"discovery_only")
        self.assertNotIn("SECRET",str(f.receipts))
        self.assertEqual(seen[0].url.params["api_key"],"SECRET")

    def test_paper_provenance_and_exact_passage(self):
        r=paper()
        self.assertEqual(r["source"]["paper"]["doi"],DOI)
        self.assertEqual(r["source"]["rights"],"CC-BY")
        self.assertEqual(r["source"]["content"],r["provenance"]["passages"][0]["text"])
        self.assertEqual(r["provenance"]["article_xml_sha256"],a.sha(XML))
        self.assertEqual(r["source"]["paper"]["metrics"],[])

    def test_paper_retraction_or_doi_mismatch(self):
        for oa,cr in [({**OA,"is_retracted":True},CR),(OA,{**CR,"updated-by":[{"DOI":"10.1234/retract"}]}),
                      (OA,{**CR,"DOI":"10.1234/other"}),({**OA,"is_retracted":None},CR)]:
            with self.subTest(oa=oa,cr=cr), self.assertRaises(ValueError):
                paper(oa,cr)

    def test_paper_license_and_identity_fail_closed(self):
        for xml in [XML.replace(b"/by/4.0",b"/by-nc/4.0"), XML.replace(b"/by/4.0",b"/by-nd/4.0"),
                    XML.replace(b"example</article-id>",b"other</article-id>"),
                    XML.replace(b">123</article-id>",b">456</article-id>"),
                    b"<!DOCTYPE article>"+XML]:
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                paper(xml=xml)

    def test_nested_jats_license_link(self):
        old=b'<license xlink:href="https://creativecommons.org/licenses/by/4.0"/>'
        nested=b'<license license-type="open-access"><license-p>Licensed under <ext-link ext-link-type="uri" xlink:href="http://creativecommons.org/licenses/by/4.0/">CC BY 4.0</ext-link>.</license-p></license>'
        r=paper(xml=XML.replace(old,nested))
        self.assertEqual(r["source"]["rights"],"CC-BY")
        self.assertEqual(r["provenance"]["license_url"],"https://creativecommons.org/licenses/by/4.0")

    def test_visible_license_uri(self):
        old=b'<license xlink:href="https://creativecommons.org/licenses/by/4.0"/>'
        nested=b'<license><license-p>Creative Commons Attribution license (https://creativecommons.org/licenses/by/4.0/).</license-p></license>'
        self.assertEqual(paper(xml=XML.replace(old,nested))["source"]["rights"],"CC-BY")

    def test_conflicting_or_ambiguous_license_not_accepted(self):
        old=b'<license xlink:href="https://creativecommons.org/licenses/by/4.0"/>'
        for nested in [
            b'<license><license-p>Creative Commons Attribution</license-p></license>',
            b'<license xlink:href="https://creativecommons.org/licenses/by/4.0"><license-p><ext-link xlink:href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY NC</ext-link></license-p></license>',
            b'<license xlink:href="https://creativecommons.org/licenses/by/4.0"><license-p>Non-commercial only</license-p></license>',
            b'<license xlink:href="https://creativecommons.org/licenses/by/4.0"><license-p>https://creativecommons.org/licenses/by/3.0/</license-p></license>',
            b'<license><license-p><ext-link xlink:href="https://creativecommons.org.evil.test/licenses/by/4.0/">CC BY</ext-link></license-p></license>',
        ]:
            with self.subTest(nested=nested), self.assertRaises(ValueError):
                paper(xml=XML.replace(old,nested))

    def test_dataset_provider_metadata(self):
        k=a.dataset_metadata(None,"kaggle","test/dataset",KAGGLE)
        f,_=fetch([(200,UCI),(200,ZENODO)])
        u=a.dataset_metadata(f,"uci","12")
        z=a.dataset_metadata(f,"zenodo","19")
        self.assertEqual([k["license"],u["license"],z["license"]],["CC0","CC-BY","CC-BY"])
        self.assertIn("zenodo-concept:18",z["aliases"])

    def test_dataset_license_unknown_rejected(self):
        for license_id in ["CC-BY-NC-4.0","CC-BY-SA-4.0","other",None]:
            with self.subTest(license=license_id), self.assertRaises(ValueError):
                a.dataset_metadata(None,"kaggle","test/dataset",{**KAGGLE,"licenses":[{"name":license_id}]})
        f,_=fetch([(200,{"data":{**UCI["data"],"license":None}})])
        with self.assertRaises(ValueError):
            a.dataset_metadata(f,"uci","12")

    def test_uci_supplemental_record_page_rights(self):
        no_license={"data":{**UCI["data"],"license":None}}
        proof={"uci_id":"12","source_url":"https://archive.ics.uci.edu/dataset/12/example",
               "license_url":"https://creativecommons.org/licenses/by/4.0",
               "excerpt":"Item license: https://creativecommons.org/licenses/by/4.0"}
        f,_=fetch([(200,no_license)])
        meta=a.dataset_metadata(f,"uci","12",proof)
        self.assertEqual(meta["supplemental_rights"]["type"],"curator_supplied_page_excerpt_unverified")
        f,_=fetch([(200,no_license)])
        with self.assertRaises(ValueError):
            a.dataset_metadata(f,"uci","12",{**proof,"source_url":"https://archive.ics.uci.edu/dataset/13/other"})

    def test_zenodo_checksum_binding(self):
        import hashlib
        payload={**ZENODO,"files":[{"key":"test.csv","size":len(CSV),
                                   "checksum":"md5:"+hashlib.md5(CSV,usedforsecurity=False).hexdigest()}]}
        f,_=fetch([(200,payload)])
        meta=a.dataset_metadata(f,"zenodo","19")
        kwargs=dict(version="19",family="zenodo-family",split="train",curator="curator-one",
                    public_non_sensitive=True,file_name="test.csv")
        a.dataset_record(meta,CSV,["x"],**kwargs)
        with self.assertRaises(ValueError):
            a.dataset_record(meta,CSV.replace(b"1,11",b"2,11"),["x"],**kwargs)

    def test_potential_identifier_rejected(self):
        with self.assertRaisesRegex(ValueError,"sensitive identifier"):
            a.compute_csv(CSV.replace(b"x,y",b"x,patient_id"),["x"])

    def test_simple_external_dtd_and_metric_lead(self):
        r=paper(xml=b'<!DOCTYPE article SYSTEM "example.dtd">'+XML.replace(
            b"controlled comparison",b"accuracy of 90% in a comparison"))
        self.assertEqual(r["provenance"]["passages"][0]["numeric_metric_leads"],["accuracy of 90%"])
        self.assertFalse(r["source"]["paper"]["metrics"])

    def test_dataset_identity_and_access(self):
        with self.assertRaises(ValueError):
            a.dataset_metadata(None,"kaggle","different/dataset",KAGGLE)
        f,_=fetch([(200,{**ZENODO,"metadata":{**ZENODO["metadata"],"access_right":"restricted"}})])
        with self.assertRaises(ValueError):
            a.dataset_metadata(f,"zenodo","19")

    def test_decimal_ground_truth(self):
        r=dataset()
        stats=r["provenance"]["statistics"]
        self.assertEqual(stats["rows"],12)
        self.assertEqual(stats["columns"]["x"],{"nonmissing":12,"missing":0,"sum":"78",
            "mean_numerator":"78","mean_denominator":12,"median":"6.5"})
        self.assertNotIn("row_hashes",r["source"]["content"])
        self.assertEqual(r["provenance"]["artifact_sha256"],a.sha(CSV))

    def test_missing_cells_and_exact_decimal(self):
        raw=b"x\n"+b"0.1\n"*10+b'""\n'
        m,_=a.compute_csv(raw,["x"])
        self.assertEqual(m["columns"]["x"]["sum"],"1.0")
        self.assertEqual(m["columns"]["x"]["missing"],1)

    def test_invalid_csvs(self):
        for raw in [b"x,x\n1,2\n",b"x\nNaN\n",b"x\n1,2\n",b"x\n1\n",
                    b"x\n=WEBSERVICE(1)\n",b"x\n1e300\n"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                a.compute_csv(raw,["x"])

    def test_privacy_attestation_required(self):
        m=a.dataset_metadata(None,"kaggle","test/dataset",KAGGLE)
        with self.assertRaises(ValueError):
            a.dataset_record(m,CSV,["x"],version="v1",family="family",split="train",
                             curator="author",public_non_sensitive=False,file_name="test.csv")

    def test_mirror_and_cross_split_detection(self):
        left=dataset()
        reordered=b"x,y\n"+b"\n".join(reversed(CSV.splitlines()[1:]))+b"\n"
        right=dataset(raw=reordered,split="eval",family="renamed-family",identifier="mirror/other")
        conflict=a.audit([left,right])[0]
        self.assertEqual(conflict["shared_distinct_rows"],12)
        self.assertTrue(conflict["cross_split"])

    def test_family_and_version_split_detection(self):
        left=dataset()
        right=dataset(raw=CSV.replace(b"1,11",b"99,99"),split="eval",version="v2")
        self.assertTrue(a.audit([left,right])[0]["same_family"])
        self.assertTrue(a.audit([left,left]))

    def test_review_handoff_stays_separate(self):
        r=paper()
        review=approve(r)
        output=a.handoff([r],[review])
        self.assertEqual(len(output["train"]),1)
        self.assertEqual(output["eval"],[])
        self.assertIn(a.digest(r),output["train"][0]["rights_basis"])
        for changed in [{**review,"reviewer":"curator-one"},{**review,"reviewer_kind":"assistant"},
                        {**review,"source_sha256":"a"*64},{**review,"checklist":dict.fromkeys(a.CHECKS,1)}]:
            with self.assertRaises(ValueError):
                a.handoff([r],[changed])
        with self.assertRaises(ValueError):
            a.handoff([r],[])
        with self.assertRaises(ValueError):
            a.handoff([r,r],[review])

    def test_fetch_budgets_redirect_and_host(self):
        f,_=fetch([(429,{})])
        with self.assertRaisesRegex(ValueError,"429"):
            f.get("https://api.openalex.org/works")
        f,_=fetch([(302,{})])
        with self.assertRaises(ValueError):
            f.get("https://api.openalex.org/works")
        f,_=fetch([(200,{})],max_requests=1)
        f.get("https://api.openalex.org/works")
        with self.assertRaises(ValueError):
            f.get("https://api.openalex.org/works")
        with self.assertRaises(ValueError):
            f.get("https://api.openalex.org.evil.test/works")
        f,_=fetch([(200,b"a"*(a.MAX_BYTES+1))])
        with self.assertRaises(ValueError):
            f.get("https://api.openalex.org/works")


if __name__=="__main__":
    unittest.main()
