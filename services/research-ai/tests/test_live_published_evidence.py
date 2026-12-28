from __future__ import annotations

import os
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from app import academic_hooks as hooks
from app.publication_integrity import (
    accepted_license, combine_catalog_records, crossref_publication,
    medical_publication, openalex_publication, publication_rejection,
    publishable_record,
)
from app.published_response import citation_dois, publication_attribution_issues
from app.retrieval_intelligence import filter_and_package_evidence, format_evidence_for_prompt, evaluate_document_relevance, llm_rerank_candidates
from app.response_verifier import verify_and_repair
from app.semantic_planner import build_deterministic_plan
from app.render import render_literature_table
from app import provider
from app.schemas import ChatRequest

PROMPT = "Compare published papers on soil moisture sensor calibration and their reported accuracy."
TITLE_A = "Soil moisture sensor calibration in controlled agricultural experiments"
TITLE_B = "Soil moisture sensor calibration under varied climatic conditions"


def record(**updates):
    # Synthetic unit-test records, never real publication claims.
    return {
        "source": "openalex", "title": TITLE_A, "doi": "10.1000/a",
        "authors": ["A. Example"], "year": 2024, "venue": "Synthetic journal",
        "publication_kind": "article", "published_version": True,
        "publication_blocked": False, "is_retracted": False,
        "abstract_license": "cc-by",
        "abstract": "Soil moisture sensor calibration. Random Forest achieved accuracy of 92.1%.",
        **updates,
    }


def plan():
    return build_deterministic_plan(PROMPT, raw_idea=PROMPT)


def pkg(rows):
    return filter_and_package_evidence(rows, plan(), require_published=True)


class PublicationPolicyTests(unittest.TestCase):
    def test_doi_syntax_not_positive_publication(self):
        for row in [
            record(published_version=False),
            record(source="arxiv"),
            record(source="semanticscholar"),
            record(venue=""),
            record(doi="10.1000/a foo", id="anything"),
            record(year=9999),
            record(authors=[]),
            record(title="Retraction notice: " + TITLE_A),
        ]:
            self.assertTrue(publication_rejection(row), row)

    def test_openalex_version_and_source_type(self):
        base = {"type": "article", "is_retracted": False,
                "primary_location": {"version": "publishedVersion", "license": "cc-by",
                                     "source": {"type": "journal"}}}
        self.assertTrue(openalex_publication(base)["published_version"])
        for version, source in [("acceptedVersion", "journal"), ("submittedVersion", "repository"),
                                ("publishedVersion", "repository")]:
            data = dict(base, primary_location={"version": version, "source": {"type": source}, "license": "cc-by"})
            self.assertFalse(openalex_publication(data)["published_version"])
        self.assertTrue(openalex_publication(dict(base, is_retracted=True))["publication_blocked"])

    def test_crossref_preprint_dataset_and_future_are_rejected(self):
        base = {"type": "journal-article", "published": {"date-parts": [[2024, 1, 1]]}}
        self.assertTrue(crossref_publication(base)["published_version"])
        for kind in ("posted-content", "dataset", "proceedings", "report"):
            self.assertFalse(crossref_publication(dict(base,type=kind))["published_version"])
        self.assertFalse(crossref_publication(dict(base,published={"date-parts":[[9999,1,1]]}))["published_version"])
        self.assertFalse(crossref_publication({"type":"journal-article"})["published_version"])
        self.assertTrue(crossref_publication(dict(base, **{"updated-by":[{"type":"retraction"}]}))["publication_blocked"])

    def test_crossref_version_of_record_license_only(self):
        base = {"type": "journal-article", "published": {"date-parts": [[2024, 1, 1]]}}
        lic = {"URL": "https://creativecommons.org/licenses/by/4.0/", "start": {"date-parts": [[2024,1,1]]}}
        self.assertEqual(crossref_publication(dict(base,license=[dict(lic, **{"content-version":"vor"})]))["abstract_license"],"cc-by")
        self.assertFalse(crossref_publication(dict(base,license=[dict(lic, **{"content-version":"am"})]))["abstract_license"])
        self.assertFalse(crossref_publication(dict(base,license=[dict(lic,start={"date-parts":[[9999,1,1]]}, **{"content-version":"vor"})]))["abstract_license"])
        self.assertFalse(accepted_license("https://creativecommons.org.evil.example/licenses/by/4.0/"))
        self.assertFalse(accepted_license("https://creativecommons.org/licenses/by-nc/4.0/"))
        self.assertFalse(accepted_license("open access"))

    def test_europepmc_preprints_and_pubmed_notice(self):
        kw={"record_id":"12345","journal":"Clinical journal"}
        self.assertTrue(medical_publication(["Journal Article"],source="MED",**kw)["published_version"])
        self.assertFalse(medical_publication(["Journal Article"],source="PPR",**kw)["published_version"])
        self.assertTrue(medical_publication(["Journal Article","Retracted Publication"],source="MED",**kw)["publication_blocked"])
        self.assertFalse(medical_publication(["Editorial"],source="MED",**kw)["published_version"])

    def test_unknown_license_is_metadata_only(self):
        p = publishable_record(record(abstract_license=None, _evidence={"untrusted":"retained?"}))
        self.assertEqual(p["abstract"],"")
        self.assertEqual(p["evidence_status"],"metadata_only")
        self.assertNotIn("_evidence",p)
        self.assertFalse(p["doi_verified"])
        self.assertTrue(p["doi_metadata_reported"])

    def test_known_license_owns_retained_excerpt(self):
        p = publishable_record(record(abstract="x"*1800))
        self.assertEqual(len(p["abstract"]),1500)
        self.assertEqual(len(p["abstract_sha256"]),64)
        self.assertEqual(p["evidence_status"],"abstract_level")

    def test_merge_preprint_does_not_donate_abstract(self):
        pre = record(source="arxiv", published_version=False, abstract="Different draft result.")
        real = record(source="crossref", abstract="", abstract_license="")
        row = combine_catalog_records(pre,real)
        self.assertEqual(row["source"],"crossref")
        self.assertEqual(row["abstract"],"")
        self.assertFalse(publication_rejection(row))

    def test_same_doi_conflicting_catalog_title_fails(self):
        first = record()
        second = record(source="crossref",title="Completely different title")
        self.assertEqual(publication_rejection(combine_catalog_records(first,second)),
                         "conflicting_catalog_identity")
        self.assertEqual(pkg([first,second]).papers, [])

    def test_late_retraction_not_discarded(self):
        first = record()
        negative = record(source="crossref",publication_blocked=True)
        # Merge a longer pool and a retraction last, including duplicate DOI.
        others = [record(doi=f"10.1000/{i}",title=TITLE_A+str(i)) for i in range(30)]
        rows = hooks._merge_papers([first], others+[negative],limit=100)
        target = next(x for x in rows if x.get("doi") == first["doi"])
        self.assertTrue(publication_rejection(target))
        self.assertNotIn(first["doi"], pkg(rows).allowed_dois)

    def test_mixed_pool_publication_and_relevance(self):
        rows = [
            record(), record(doi="10.1000/pre",title=TITLE_B,published_version=False),
            record(doi="10.1000/meta",title=TITLE_B,abstract_license=""),
            record(doi="10.1000/noise",title="Electoral voting behaviour",abstract="Survey of elections."),
            record(doi="10.1000/retracted",title=TITLE_B,is_retracted=True),
        ]
        evidence=pkg(rows)
        self.assertEqual(set(evidence.allowed_dois),{"10.1000/a","10.1000/meta"})
        self.assertEqual(evidence.retrieval_status,"completed_with_evidence")
        self.assertTrue(evidence.published_only)
        self.assertEqual(next(p for p in evidence.papers if p.doi=="10.1000/meta").extracted_results,[])
        self.assertEqual(next(p for p in evidence.papers if p.doi=="10.1000/a").evidence_status,"abstract_level")
        self.assertIn("not independently resolved",format_evidence_for_prompt(evidence))

    def test_related_work_not_direct_when_task_is_missing(self):
        # The abstract mentions the method incidentally, but the title and task
        # describe habitat monitoring. Don't label it a direct detector comparison.
        paper={"title":"Humpback whale vocalizations in coastal habitats",
               "abstract":"Automated detection of humpback whale vocalizations was used during coastal habitat monitoring."}
        _, strict_rel, _, _ = evaluate_document_relevance(
            paper,scientific_concepts=["automated","detection","humpback","whale","vocalizations"],
            scientific_topic="automated detection humpback whale vocalizations",strict_direct=True)
        self.assertNotEqual(strict_rel,"direct")
        paper["title"]="Automated detection of humpback whale vocalizations"
        _, strict_rel, _, _ = evaluate_document_relevance(
            paper,scientific_concepts=["automated","detection","humpback","whale","vocalizations"],
            scientific_topic="automated detection humpback whale vocalizations",strict_direct=True)
        self.assertEqual(strict_rel,"direct")

    def test_reranker_cannot_promote_related_record(self):
        p = {"title":"Related research", "relevance_type":"background", "relevance_score":0.55}
        kept, used = llm_rerank_candidates([p],user_goal="research",scientific_topic="topic",
            excluded_concepts=[],llm_call=lambda *_:{"evaluations":[{"index":0,"keep":True,"relevance_score":1.0,"relevance_type":"direct"}]})
        self.assertTrue(used)
        self.assertEqual(kept[0]["relevance_type"],"background")

    def test_strict_renderer_labels_metadata_only_and_abstract_level(self):
        e=pkg([record(),record(doi="10.1000/b",title=TITLE_B,abstract_license="")])
        rows=provider._evidence_to_legacy_papers(e)
        rendered=render_literature_table(rows,allowed_dois=set(e.allowed_dois))
        self.assertIn("Catalog-confirmed published literature",rendered)
        self.assertIn("metadata_only",rendered)
        self.assertIn("abstract_level",rendered)
        self.assertIn("not independently resolved or full-text verified",rendered)

    def test_real_adapter_schema_nested_journal_and_license(self):
        fake = {"resultList":{"result":[{"source":"MED","id":"12345","pubTypeList":{"pubType":["Journal Article"]},
               "journalInfo":{"journal":{"title":"Synthetic journal"}},"pubYear":"2024","doi":"10.1000/a",
               "title":TITLE_A,"authorString":"A. Example","license":"cc by","abstractText":"Result."}]}}
        with patch.object(hooks,"_http_get_json",return_value=fake):
            row = hooks._europepmc_search("soil calibration",limit=3)[0]
        self.assertFalse(publication_rejection(row))
        self.assertEqual(row["abstract_license"],"cc-by")
        self.assertEqual(row["venue"],"Synthetic journal")

    def test_crossref_adapter_search_query_filters_and_publication_type(self):
        mock = {"message":{"items":[{"type":"journal-article","published":{"date-parts":[[2024,1,1]]},
                "title":[TITLE_A],"DOI":"10.1000/a","author":[{"given":"A.","family":"Example"}],
                "container-title":["Synthetic journal"]}]}}
        with patch.object(hooks,"_http_get_json",return_value=mock) as fetch:
            row = hooks._crossref_search("soil calibration",limit=3)[0]
        param = parse_qs(urlparse(fetch.call_args.args[0]).query)
        self.assertIn("type:journal-article",param["filter"][0])
        self.assertFalse(publication_rejection(row))

    def test_round_robin_catalog_fallback_avoids_arxiv_and_backfill(self):
        with patch.dict(os.environ,{"LITERATURE_RETRIEVAL":"on"}), \
             patch.object(hooks,"_crossref_search",side_effect=TimeoutError), \
             patch.object(hooks,"_openalex_search",return_value=[record()]), \
             patch.object(hooks,"_europepmc_search",return_value=[]), \
             patch.object(hooks,"_pubmed_search",return_value=[]), \
             patch.object(hooks,"_arxiv_search") as arxiv, \
             patch.object(hooks,"_backfill_missing_abstracts") as backfill:
            rows, failures = hooks.search_literature_candidates(["soil calibration"],budget_sec=3)
        self.assertEqual(len(rows),1)
        self.assertIn("crossref:TimeoutError",failures)
        arxiv.assert_not_called()
        backfill.assert_not_called()


class PublishedResponseTests(unittest.TestCase):
    def setUp(self):
        self.evidence = pkg([record(),record(title=TITLE_B,doi="10.1000/b",
                            abstract="Soil moisture sensor calibration. Random Forest achieved accuracy of 71.3%.")])
        self.assertEqual(len(self.evidence.papers),2)

    def test_balanced_and_encoded_doi_refs(self):
        self.assertEqual(citation_dois("[link](https://doi.org/10.1000/abc(1))."),
                         {"10.1000/abc(1)"})
        self.assertEqual(citation_dois("https://doi.org/10%2E1000%2Fxyz"),{"10.1000/xyz"})
        self.assertEqual(citation_dois("https://doi.org/bogus"),{"[malformed DOI URL]"})

    def test_supported_same_source_claim(self):
        self.assertEqual(publication_attribution_issues("Random Forest achieved accuracy of 92.1% — 10.1000/a",self.evidence),[])

    def test_swapping_same_pool_metrics_is_unsafe(self):
        issues=publication_attribution_issues("Random Forest achieved accuracy of 71.3% — 10.1000/a",self.evidence)
        self.assertIn("source_metric_not_supported",issues)

    def test_unit_and_method_mismatch(self):
        self.assertIn("source_metric_not_supported",publication_attribution_issues("SVM achieved accuracy of 92.1% — 10.1000/a",self.evidence))
        self.assertIn("source_metric_not_supported",publication_attribution_issues("Random Forest achieved accuracy of 92.1 — 10.1000/a",self.evidence))

    def test_identifier_title_conflict(self):
        self.assertIn("source_title_identifier_mismatch",publication_attribution_issues(TITLE_B+" — 10.1000/a",self.evidence))

    def test_metadata_only_claim_is_unsafe(self):
        meta=pkg([record(abstract_license="")])
        self.assertIn("claim_from_metadata_only",publication_attribution_issues("The study reported improved calibration — 10.1000/a",meta))
        self.assertEqual(publication_attribution_issues(TITLE_A+" (2024) — 10.1000/a",meta),[])

    def test_unconfirmed_author_year_claim_is_unsafe(self):
        self.assertIn("unconfirmed_author_year",publication_attribution_issues("Smith et al. (2021) found improved calibration.",self.evidence))

    def test_invalid_doi_hides_whole_generated_claim_not_just_identifier(self):
        raw="The study reported accuracy of 99.99% using a secret method. DOI: 10.1000/unknown"
        answer, report = verify_and_repair(reply=raw,user_message=PROMPT,plan=plan(),evidence=self.evidence)
        self.assertNotIn("99.99",answer)
        self.assertNotIn("secret method",answer)
        self.assertNotIn("10.1000/unknown",answer)
        self.assertIn("withheld",answer)
        self.assertFalse(report.passed)
        self.assertTrue(report.sanitized)

    def test_markdown_table_wrong_claim_and_missing_source(self):
        raw="| Paper | DOI | Metric | Value |\n| --- | --- | --- | --- |\n| Fake title | 10.1000/a | accuracy | 71.3% |"
        self.assertIn("source_metric_not_supported",publication_attribution_issues(raw,self.evidence))
        raw="| Paper | DOI | Metric | Value |\n| --- | --- | --- | --- |\n| Fake title (2022) | n/a | accuracy | 71.3% |"
        self.assertIn("paper_table_row_without_source",publication_attribution_issues(raw,self.evidence))

    def test_live_run_chat_does_not_scrub_bad_doi_before_validation(self):
        bad = {
            "status":"ok","output":{"reply":"The study reported 99.99% accuracy by a secret invented method. DOI: 10.1000/fake"},
            "warnings":[],"evidence_refs":["10.1000/fake"],
        }
        config = {"AI_MODE":"live","UNIVERSAL_INTELLIGENCE_MODE":"on","UNIVERSAL_LLM_PLANNER":"off",
                  "GROQ_API_KEY":"gsk_test","GEMINI_API_KEY":"","OPENROUTER_API_KEY":"","HF_TOKEN":""}
        with patch.dict(os.environ,config,clear=True), \
             patch("app.academic_hooks.search_literature_candidates",return_value=([record()],[])), \
             patch("app.provider._call_routed_json",return_value=(bad,"groq","test")):
            result=provider.run_chat(ChatRequest(raw_idea=PROMPT,user_message=PROMPT))
        self.assertIn("withheld",result.output["reply"])
        self.assertNotIn("99.99",result.output["reply"])
        self.assertNotIn("10.1000/fake",result.output["reply"])
        self.assertIn("10.1000/a",result.evidence_refs)
        self.assertNotIn("10.1000/fake",result.evidence_refs)
        self.assertTrue(any("not passed" in warning for warning in result.warnings))

    def test_empty_pool_hides_unbound_source_claim(self):
        answer,report=verify_and_repair(reply="Previous studies reported an unprecedented result.",user_message=PROMPT,plan=plan(),evidence=pkg([]))
        self.assertNotIn("unprecedented",answer)
        self.assertIn("No relevant published records",answer)
        self.assertFalse(report.passed)


if __name__=="__main__":
    unittest.main()
