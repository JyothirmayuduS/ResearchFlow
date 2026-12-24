"""C.2: contract probes, local data adapter and fail-closed development gate."""
import csv
import io
import unittest
import httpx
from training import acquire_research as a
from training import stage551c2_pilot as p


def fixture(name):
    spec=p.BUNDLED[name]
    out=io.StringIO(newline="")
    w=csv.writer(out,lineterminator="\n")
    w.writerow([spec["rows"],len(spec["headers"]),*spec["labels"]])
    for i in range(spec["rows"]):
        w.writerow([str(i+j) for j in range(len(spec["headers"]))]+[i%3])
    return out.getvalue().encode()


class LivePilotTests(unittest.TestCase):
    def test_bundled_exact_numeric_stats(self):
        record=p.bundled_record("iris",fixture("iris"),"fixture")
        stats=record["provenance"]["statistics"]
        self.assertEqual(stats["rows"],150)
        self.assertEqual(stats["columns"]["sepal_length_cm"]["sum"],"11175")
        self.assertEqual(stats["class_counts"],{"setosa":50,"versicolor":50,"virginica":50})
        self.assertEqual(record["split"],"train")
        self.assertEqual(record["status"],"quarantined")
        self.assertEqual(record["provenance"]["acquisition_mode"],"bundled_dataset_development_only")
        self.assertIsNone(record["provenance"]["metadata_sha256"])
        self.assertFalse(record["provenance"]["fetch_receipts"])
        self.assertNotIn("row_hashes",record["source"]["content"])

    def test_all_wine_columns(self):
        record=p.bundled_record("wine",fixture("wine"),"fixture")
        self.assertEqual(len(record["provenance"]["statistics"]["columns"]),13)
        self.assertEqual(record["provenance"]["statistics"]["rows"],178)
        self.assertEqual(record["provenance"]["original_resource_sha256"],a.sha(fixture("wine")))

    def test_tampered_package_header_and_rows(self):
        raw=fixture("iris")
        for bad in [raw.replace(b"150,4",b"149,4",1),raw.rsplit(b"\n",2)[0]+b"\n",
                    raw.replace(b",0\n",b",99\n",1)]:
            with self.subTest(bad=bad[:50]),self.assertRaises(ValueError):
                p.bundled_record("iris",bad,"fixture")

    def test_development_only_never_handed_off_even_with_approval(self):
        r=p.bundled_record("iris",fixture("iris"),"fixture")
        review={**a.review_queue([r])[0],"reviewer":"human-fixture","reviewer_kind":"human",
                "verdict":"approved","reviewed_on":"2026-12-24","notes":"Fixture declaration only",
                "checklist":dict.fromkeys(a.CHECKS,True)}
        with self.assertRaisesRegex(ValueError,"Development-only"):
            a.handoff([r],[review])

    def test_family_alias_tracks_mirrors(self):
        record=p.bundled_record("iris",fixture("iris"),"fixture")
        self.assertIn("doi:10.24432/c56c76",record["aliases"])
        self.assertIn("uci:53",record["aliases"])

    def test_utf16_xml_rejected(self):
        xml='<?xml version="1.0" encoding="UTF-16"?><article />'.encode("utf-16")
        with self.assertRaises(ValueError):
            a.parse_article(xml,p.PAPER_DOI,p.PAPER_PMC)

    def test_smoke_failure_isolated_and_sanitized(self):
        def bad(req):
            raise httpx.ConnectError("DO NOT LEAK SECRET",request=req)
        def factory():
            return a.Fetcher(client=httpx.Client(transport=httpx.MockTransport(bad)),delay=0,max_requests=1)
        report=p.smoke(factory)
        self.assertEqual(set(report["results"]),set(p.PROVIDERS))
        self.assertEqual(report["live_probe_pass_count"],0)
        self.assertNotIn("SECRET",str(report))
        self.assertFalse(report["candidate_training_eligible"])

    def test_smoke_partial_success_not_approval(self):
        def handler(req):
            if req.url.host=="api.crossref.org":
                return httpx.Response(200,json={"message":{"DOI":p.PAPER_DOI}})
            if req.url.host=="archive.ics.uci.edu":
                return httpx.Response(200,json={"data":{"uci_id":53}})
            return httpx.Response(429)
        def factory():
            return a.Fetcher(client=httpx.Client(transport=httpx.MockTransport(handler)),delay=0,max_requests=1)
        report=p.smoke(factory)
        self.assertEqual(report["live_probe_pass_count"],2)
        self.assertFalse(report["results"]["uci"]["details"]["license_field_present"])
        self.assertFalse(report["end_to_end_acquisition_validated"])
        self.assertFalse(report["candidate_training_eligible"])

    def test_real_installed_package_if_present(self):
        try:
            p.metadata.distribution("scikit-learn")
        except p.metadata.PackageNotFoundError:
            self.skipTest("Optional scikit-learn package not installed")
        report=p.local_pilot()
        self.assertEqual([r["provenance"]["statistics"]["rows"] for r in report["records"]],[150,178])
        self.assertEqual(report["conflicts"],[])
        self.assertEqual(len(report["review_queue"]),2)
        self.assertTrue(all(r["verdict"]=="pending" for r in report["review_queue"]))
        self.assertFalse(report["release_eligible"])


if __name__=="__main__":
    unittest.main()
