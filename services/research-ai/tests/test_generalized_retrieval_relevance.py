"""Generalized retrieval, relevance, and report-contract regressions.

Nitrate is one diagnostic fixture. The same contracts are checked on an
unfamiliar non-nitrate topic. Production ranking must not depend on either
topic name.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.academic_hooks import _rank_and_trim, _search_queries  # noqa: E402
from app.datasets import (  # noqa: E402
    escape_untrusted_markdown,
    lookup_dataset_records,
    render_verified_datasets,
    set_dataset_record_fetcher,
    validated_dataset_record_url,
)
from app import datasets as dataset_module  # noqa: E402
from app.doi_verify import classify_relevance, intent_targets, paper_passes_topic_gate  # noqa: E402
from app.render import apply_deterministic_facts  # noqa: E402
from app.research_intent import parse_research_intent, search_context_from_intent  # noqa: E402

NITRATE_PROMPT = (
    "I'm a final-year B.Tech student working on an affordable environmental monitoring "
    "research project. I want to investigate whether smartphone-based imaging can estimate "
    "nitrate concentration in agricultural water samples without relying on expensive "
    "laboratory equipment. My initial idea is to develop a low-cost system using controlled "
    "smartphone photography, colorimetric test strips and computer vision or machine learning. "
    "Please include literature, datasets, methods, evaluation, and novelty. Do not declare "
    "the idea novel simply because the exact combination of words is uncommon. Clearly separate "
    "published experimental results from suggested performance targets. Do not list a generic "
    "dataset portal as a verified dataset record."
)

ANTHOCYANIN_PROMPT = (
    "I'm a final-year undergraduate student working on an affordable agricultural imaging "
    "project. I want to estimate foliar anthocyanin from canopy photographs using a cheap "
    "camera and regression. Include literature, datasets, methods, evaluation, and novelty."
)

OFF_TOPIC = {
    "title": "Tevatron-for-LHC Report of the QCD Working Group",
    "abstract": (
        "The experiments at Run 2 of the Tevatron have each accumulated over 1 inverse "
        "femtobarn of high-transverse momentum data. This working group report tests QCD."
    ),
    "doi": "10.1000/qcd.1",
    "year": 2006,
    "authors": ["A"],
    "venue": "arXiv",
    "source": "arxiv",
}

NITRATE_PAPER = {
    "title": "Smartphone imaging estimates nitrate concentration in water",
    "abstract": (
        "A smartphone camera records colorimetric test strips and regression estimates "
        "nitrate concentration in agricultural water samples."
    ),
    "doi": "10.1000/nitrate.1",
    "year": 2023,
    "authors": ["B"],
    "venue": "Sensors",
    "source": "openalex",
}

ANTHOCYANIN_PAPER = {
    "title": "Foliar anthocyanin estimation from canopy photographs",
    "abstract": "Canopy photographs and regression estimate foliar anthocyanin.",
    "doi": "10.1000/anth.1",
    "year": 2022,
    "authors": ["C"],
    "venue": "Remote Sensing",
    "source": "openalex",
}


class QueryConstructionTests(unittest.TestCase):
    def test_nitrate_fixture_queries_lead_with_the_scientific_ask(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)
        queries = _search_queries(NITRATE_PROMPT)
        first = queries[0].lower()
        self.assertIn("nitrate", intent.search_terms)
        self.assertNotIn("b.tech", intent.search_terms)
        self.assertNotIn("affordable", intent.search_terms)
        self.assertIn("nitrate", first)
        self.assertFalse(first.startswith("final-year"))
        self.assertNotIn("b.tech", first)
        self.assertTrue(any(token in first for token in ("colorimetric", "smartphone", "imaging")))

    def test_unfamiliar_topic_queries_lead_with_its_own_target(self) -> None:
        queries = _search_queries(ANTHOCYANIN_PROMPT)
        first = queries[0].lower()
        self.assertIn("anthocyanin", first)
        self.assertNotIn("nitrate", first)
        self.assertNotIn("undergraduate", first)
        self.assertFalse(first.startswith("final-year"))

    def test_search_context_keeps_the_scientific_target(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)
        context = search_context_from_intent(intent)
        reparsed = parse_research_intent(context)
        self.assertIn("nitrate", intent_targets(reparsed))
        self.assertNotIn("smartphone", intent_targets(reparsed))
        self.assertNotIn("chemical", intent_targets(reparsed))
        first = _search_queries(context)[0].lower()
        self.assertIn("nitrate", first)
        self.assertFalse(first.startswith("colorimetric"))
        self.assertNotIn("b.tech", first)


class RelevanceTests(unittest.TestCase):
    def test_generic_overlap_does_not_make_an_off_topic_paper_direct(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)
        self.assertFalse(paper_passes_topic_gate(OFF_TOPIC, intent))
        self.assertEqual(classify_relevance(OFF_TOPIC, intent), "irrelevant")
        self.assertEqual(classify_relevance(NITRATE_PAPER, intent), "direct")

    def test_unfamiliar_topic_keeps_its_own_direct_paper(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        self.assertEqual(classify_relevance(ANTHOCYANIN_PAPER, intent), "direct")
        self.assertNotEqual(classify_relevance(NITRATE_PAPER, intent), "direct")
        self.assertEqual(classify_relevance(OFF_TOPIC, intent), "irrelevant")

    def test_shared_method_words_do_not_make_an_off_target_paper_direct(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)
        context_intent = parse_research_intent(search_context_from_intent(intent))
        off_target = {
            "title": "A Low-Cost Diabetic Retinopathy Screening Tool Using a Smartphone and Machine Learning Algorithm",
            "abstract": "Smartphone imaging and machine learning screen diabetic retinopathy.",
            "doi": "10.1000/retina.1",
        }
        method_neighbour = {
            "title": "Machine learning-enhanced portable colorimetric system for NPK nutrient classification",
            "abstract": "Colorimetric sensing and machine learning classify NPK nutrients in fertilizer.",
            "doi": "10.1000/npk.1",
        }
        reagent_mention = {
            "title": "Paper-based colorimetric determination of iron in water",
            "abstract": (
                "Filter-paper strips coated with copper nitrate measure iron in water "
                "from a smartphone photograph."
            ),
            "doi": "10.1000/iron.1",
        }
        other_sample = {
            "title": "Smartphone-based colorimetric study of adulterated food samples",
            "abstract": (
                "Food slices were treated with nitrate salts, and the resulting nitrate "
                "concentration was analysed."
            ),
            "doi": "10.1000/food.1",
        }
        for parsed in (intent, context_intent):
            self.assertNotEqual(classify_relevance(off_target, parsed), "direct")
            self.assertNotEqual(classify_relevance(method_neighbour, parsed), "direct")
            self.assertNotEqual(classify_relevance(reagent_mention, parsed), "direct")
            self.assertNotEqual(classify_relevance(other_sample, parsed), "direct")
            self.assertEqual(classify_relevance(NITRATE_PAPER, parsed), "direct")
        ranked = _rank_and_trim(
            [off_target, method_neighbour, reagent_mention, other_sample, NITRATE_PAPER],
            limit=8,
            query=search_context_from_intent(intent),
        )
        titles = [paper.get("title") for paper in ranked]
        self.assertIn(NITRATE_PAPER["title"], titles)
        self.assertNotIn(off_target["title"], titles)
        self.assertNotIn(method_neighbour["title"], titles)
        self.assertNotIn(reagent_mention["title"], titles)
        self.assertNotIn(other_sample["title"], titles)

    def test_rank_keeps_the_direct_paper_and_drops_the_off_topic_paper(self) -> None:
        ranked = _rank_and_trim(
            [OFF_TOPIC, NITRATE_PAPER],
            limit=8,
            query=NITRATE_PROMPT,
        )
        titles = [paper.get("title") for paper in ranked]
        self.assertIn(NITRATE_PAPER["title"], titles)
        self.assertNotIn(OFF_TOPIC["title"], titles)

    def test_plural_and_measurement_head_still_keep_the_asked_analyte(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        plural = {
            "title": "Estimation of anthocyanins in leaves from hyperspectral data",
            "abstract": "Hyperspectral images estimate anthocyanin concentrations in leaves.",
            "doi": "10.1000/anth.plural",
        }
        headed = {
            "title": "Image-based phenotyping to estimate anthocyanin concentrations in lettuce",
            "abstract": "Canopy photographs and regression estimate anthocyanin concentrations.",
            "doi": "10.1000/anth.head",
        }
        lab_only = {
            "title": "Anthocyanin concentrations in fruit and leaf tissue of blueberry",
            "abstract": "Total anthocyanin concentrations were evaluated in leaf tissue.",
            "doi": "10.1000/anth.lab",
        }
        self.assertEqual(classify_relevance(plural, intent), "direct")
        self.assertEqual(classify_relevance(headed, intent), "direct")
        self.assertNotEqual(classify_relevance(lab_only, intent), "direct")
        ranked = _rank_and_trim([plural, headed, OFF_TOPIC], limit=8, query=ANTHOCYANIN_PROMPT)
        titles = [paper.get("title") for paper in ranked]
        self.assertIn(plural["title"], titles)
        self.assertIn(headed["title"], titles)
        self.assertNotIn(OFF_TOPIC["title"], titles)

    def test_short_target_does_not_match_inside_another_word(self) -> None:
        prompt = (
            "Monitor hostel drinking-water tank turbidity and pH with a cheap sensor. "
            "Include literature and datasets."
        )
        intent = parse_research_intent(prompt)
        real = {
            "title": "pH and turbidity monitoring of hostel drinking water",
            "abstract": "A cheap sensor measures pH and turbidity in hostel drinking-water tanks.",
            "doi": "10.1000/ph.real",
        }
        phosphate = {
            "title": "Phosphate sensors for hostel drinking water",
            "abstract": "We measure phosphate in hostel drinking-water tanks with a cheap sensor.",
            "doi": "10.1000/ph.phosphate",
        }
        phosphorus = {
            "title": "Phosphorus in hostel water",
            "abstract": "Phosphorus concentration in hostel drinking water was measured with a sensor.",
            "doi": "10.1000/ph.phosphorus",
        }
        photo = {
            "title": "Smartphone photography of plant leaves",
            "abstract": "We photograph leaves and measure phosphate with a color chart.",
            "doi": "10.1000/ph.photo",
        }
        self.assertIn("ph", intent_targets(intent))
        self.assertEqual(classify_relevance(real, intent), "direct")
        self.assertNotEqual(classify_relevance(phosphate, intent), "direct")
        self.assertNotEqual(classify_relevance(phosphorus, intent), "direct")
        self.assertNotEqual(classify_relevance(photo, intent), "direct")
        ranked = _rank_and_trim([phosphate, phosphorus, photo, real], limit=8, query=prompt)
        titles = [paper.get("title") for paper in ranked]
        self.assertEqual(titles, [real["title"]])

    def test_index_or_covariate_mention_is_not_a_direct_measurement(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        index_only = {
            "title": "GWAS of salt tolerance in soybean",
            "abstract": (
                "A stepwise regression analysis indicated that the Anthocyanin "
                "Reflectance Index is an informative index of foliar health under salt stress. "
                "RGB cameras collected canopy images."
            ),
            "doi": "10.1000/anth.index",
        }
        covariate = {
            "title": "Camera phenology and leaf redness",
            "abstract": (
                "Canopy redness correlated with the vegetation index for anthocyanin "
                "concentration, which helps quantify vegetation senescence."
            ),
            "doi": "10.1000/anth.pheno",
        }
        self.assertNotEqual(classify_relevance(index_only, intent), "direct")
        self.assertNotEqual(classify_relevance(covariate, intent), "direct")
        water = parse_research_intent(
            "Monitor hostel drinking-water tank turbidity and pH with a cheap sensor."
        )
        organic = {
            "title": "UV absorbance sensor for organic matter in drinking water",
            "abstract": (
                "The sensor estimates organic matter. Turbidity within regulatory "
                "limits contributed less than the limit of quantification."
            ),
            "doi": "10.1000/water.uv",
        }
        self.assertNotEqual(classify_relevance(organic, water), "direct")

    def test_lead_query_keeps_the_named_measurement_setup(self) -> None:
        prompt = (
            "I'm a master's student in environmental chemistry. I want to estimate "
            "dissolved organic carbon in peatland streams using UAV hyperspectral "
            "imagery and ridge regression. Include literature, datasets, and novelty."
        )
        first = _search_queries(prompt)[0].lower()
        self.assertIn("dissolved", first)
        self.assertIn("carbon", first)
        self.assertIn("hyperspectral", first)
        self.assertIn("uav", first)
        ppg = (
            "I want to develop a low-cost wearable wrist PPG heart-rate estimation "
            "system for walking and jogging. Improve accuracy under motion artefacts."
        )
        intent = parse_research_intent(ppg)
        self.assertIn("heart rate", intent_targets(intent))
        self.assertNotIn("artefact", intent_targets(intent))
        self.assertNotIn("walking jogging artefact", intent_targets(intent))

    def test_longer_analyte_does_not_accept_a_bare_head_noun(self) -> None:
        prompt = (
            "I'm a master's student in environmental chemistry. I want to estimate "
            "dissolved organic carbon in peatland streams using UAV hyperspectral "
            "imagery and ridge regression. Include literature, datasets, and novelty."
        )
        intent = parse_research_intent(prompt)
        direct = {
            "title": "Hyperspectral estimation of dissolved organic carbon in streams",
            "abstract": (
                "UAV hyperspectral imagery and regression estimate dissolved organic "
                "carbon concentration in peatland streams."
            ),
            "doi": "10.1000/doc.1",
        }
        head_only = {
            "title": "Carbon stock of a degraded peatland",
            "abstract": "Peatlands store carbon and act as carbon sinks.",
            "doi": "10.1000/doc.stock",
        }
        suffix_only = {
            "title": "Peatland organic carbon accumulation under warming",
            "abstract": "Organic carbon accumulation in peat soils changed after warming.",
            "doi": "10.1000/doc.soil",
        }
        self.assertIn("dissolved organic carbon", intent_targets(intent))
        self.assertNotIn("carbon", intent_targets(intent))
        self.assertEqual(classify_relevance(direct, intent), "direct")
        self.assertNotEqual(classify_relevance(head_only, intent), "direct")
        self.assertNotEqual(classify_relevance(suffix_only, intent), "direct")
        lab_only = {
            "title": "Dissolved organic carbon concentrations across peatland hillslopes",
            "abstract": (
                "Dissolved organic carbon concentrations were measured in peatland pore water."
            ),
            "doi": "10.1000/doc.lab",
        }
        self.assertNotEqual(classify_relevance(lab_only, intent), "direct")
        ranked = _rank_and_trim(
            [direct, head_only, suffix_only, lab_only],
            limit=8,
            query=prompt,
        )
        titles = [paper.get("title") for paper in ranked]
        self.assertEqual(titles, [direct["title"]])
        first = _search_queries(prompt)[0].lower()
        self.assertIn("dissolved", first)
        self.assertIn("carbon", first)
        self.assertNotIn("cheap", first)

    def test_missing_relevant_literature_is_reported_instead_of_filled(self) -> None:
        ranked = _rank_and_trim([OFF_TOPIC], limit=8, query=NITRATE_PROMPT)
        self.assertEqual(ranked, [])
        intent = parse_research_intent(NITRATE_PROMPT)
        rendered = apply_deterministic_facts(
            "## Research Problem\n\nNitrate question.\n\n## Existing literature\n\nNone yet.\n",
            intent,
            ranked,
        )
        self.assertIn("Directly relevant literature was not retrieved", rendered)
        self.assertNotIn(OFF_TOPIC["title"], rendered)
        self.assertIn("Novelty remains unverified", rendered)


class ReportContractTests(unittest.TestCase):
    def tearDown(self) -> None:
        set_dataset_record_fetcher(None)

    def test_unsupported_thresholds_are_marked_proposed(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)
        reply = (
            "## Research Problem\n\nEstimate the target.\n\n"
            "## Experimental evaluation\n\n"
            "Strong: RMSE ≤ 2.5 mg/L.\n"
            "The naive baseline target is MAE ≤ 8.0 mg/L.\n"
        )
        rendered = apply_deterministic_facts(reply, intent, [NITRATE_PAPER])
        self.assertIn("Proposed experimental target, not a published result", rendered)
        self.assertIn("RMSE ≤ 2.5", rendered)

    def test_conflicting_ranges_are_marked_unverified(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        reply = (
            "## Research Problem\n\n"
            "Estimate anthocyanin from 0 to 50 mg/L.\n\n"
            "## Dataset investigation\n\n"
            "Prepare standards at 0, 10, 25, 50, and 100 mg/L.\n"
        )
        rendered = apply_deterministic_facts(reply, intent, [ANTHOCYANIN_PAPER])
        self.assertIn("Experimental range is unverified", rendered)

    def test_portals_are_not_verified_dataset_records(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)
        rendered = render_verified_datasets(intent)
        self.assertIn("No suitable verified dataset record was found.", rendered)
        self.assertIn("They are not verified dataset records.", rendered)
        self.assertIn("[status=verified_portal]", rendered)
        self.assertNotIn("[status=verified_record]", rendered)
        self.assertIn("nitrate", rendered.lower())
        self.assertNotIn("b.tech", rendered.lower())

    def test_record_lookup_keeps_only_matching_verified_records(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)

        def fetcher(query: str) -> list[dict[str, str]]:
            self.assertIn("anthocyanin", query)
            return [
                {
                    "name": "Foliar anthocyanin canopy photograph records",
                    "url": "https://zenodo.org/records/12345",
                    "identifier": "12345",
                    "license": "cc-by-4.0",
                    "description": "Canopy photographs labeled with foliar anthocyanin.",
                    "labels": "anthocyanin, canopy",
                    "verification_status": "verified_record",
                },
                {
                    "name": "Unrelated particle physics tables",
                    "url": "https://zenodo.org/records/999",
                    "description": "Collider event counts.",
                    "labels": "physics",
                    "verification_status": "verified_record",
                },
            ]

        set_dataset_record_fetcher(fetcher)
        records = lookup_dataset_records(intent)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["url"], "https://zenodo.org/records/12345")
        rendered = render_verified_datasets(intent)
        self.assertIn("https://zenodo.org/records/12345", rendered)
        self.assertIn("[status=verified_record", rendered)
        self.assertIn("identifier: 12345", rendered)
        self.assertIn("license: cc\\-by\\-4\\.0", rendered)
        self.assertIn("variables: anthocyanin, canopy", rendered)
        self.assertNotIn("records/999", rendered)

    def test_generic_method_records_are_not_verified_datasets(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)

        def fetcher(query: str) -> list[dict[str, str]]:
            self.assertIn("nitrate", query)
            return [
                {
                    "name": "Machine Learning in Computer Vision",
                    "url": "https://zenodo.org/records/ml-vision",
                    "description": "A smartphone computer vision and machine learning collection.",
                    "labels": "computer, machine, learning",
                    "verification_status": "verified_record",
                },
                {
                    "name": "Colorimetric nitrate measurements in agricultural water",
                    "url": "https://zenodo.org/records/nitrate-water",
                    "description": "Nitrate concentration measured with colorimetric water assays.",
                },
                {
                    "name": "Expedition spectrophotometry tables",
                    "url": "https://zenodo.org/records/spectrophotometry",
                    "description": "Interstitial water measured by colorimetric methods, including nitrate.",
                    "labels": "nitrate, water",
                    "verification_status": "verified_record",
                },
            ]

        set_dataset_record_fetcher(fetcher)
        records = lookup_dataset_records(intent)
        urls = [record["url"] for record in records]
        self.assertEqual(urls, ["https://zenodo.org/records/nitrate-water"])
        rendered = render_verified_datasets(intent)
        self.assertIn("records/nitrate-water", rendered)
        self.assertNotIn("records/ml-vision", rendered)

    def test_sample_only_record_is_not_a_verified_measurement_dataset(self) -> None:
        intent = parse_research_intent(
            "I want to estimate dissolved organic carbon in peatland streams using "
            "UAV hyperspectral imagery and ridge regression. Include datasets."
        )

        def fetcher(query: str) -> list[dict[str, str]]:
            return [
                {
                    "name": "Dissolved organic carbon in drained boreal peatland",
                    "url": "https://zenodo.org/records/peat-doc",
                    "description": "Ground water and ditch water quality data in drained peatlands.",
                    "labels": "peatland, carbon",
                },
                {
                    "name": "UAV hyperspectral dissolved organic carbon in streams",
                    "url": "https://zenodo.org/records/uav-doc",
                    "description": "UAV hyperspectral imagery labeled with dissolved organic carbon.",
                    "labels": "dissolved organic carbon, hyperspectral",
                },
            ]

        set_dataset_record_fetcher(fetcher)
        records = lookup_dataset_records(intent)
        self.assertEqual([record["url"] for record in records], ["https://zenodo.org/records/uav-doc"])

    def test_methodology_is_marked_proposed_without_direct_papers(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        rendered = apply_deterministic_facts(
            "## Recommended methodology\n\nUse a fixed lamp and a gray card.\n\n## Limitations\n\nLight.\n",
            intent,
            [],
        )
        self.assertIn("proposed adaptation", rendered.lower())
        self.assertIn("not a literature-supported method", rendered.lower())

    def test_direct_methodology_cites_the_supporting_paper(self) -> None:
        intent = parse_research_intent(NITRATE_PROMPT)
        rendered = apply_deterministic_facts(
            "## Recommended methodology\n\nUse colorimetric strips.\n\n## Limitations\n\nLight.\n",
            intent,
            [NITRATE_PAPER],
        )
        self.assertIn("Literature-supported steps", rendered)
        self.assertIn(NITRATE_PAPER["title"], rendered)
        self.assertIn(NITRATE_PAPER["doi"], rendered)

    def test_report_sections_agree_when_relevant_literature_is_missing(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        rendered = apply_deterministic_facts(
            "## Research question\n\nCan canopy photographs estimate the target?\n\n"
            "## Existing literature\n\nNone yet.\n\n"
            "## Novelty\n\nThe idea is novel.\n\n"
            "## Recommended methodology\n\nUse a gray card.\n\n"
            "## Experimental evaluation\n\nStrong: RMSE ≤ 2.5.\n",
            intent,
            [OFF_TOPIC],
        )
        self.assertIn("Directly relevant literature was not retrieved", rendered)
        self.assertNotIn(OFF_TOPIC["title"], rendered)
        self.assertNotIn(OFF_TOPIC["doi"], rendered)
        self.assertNotIn("idea is novel", rendered.lower())
        self.assertIn("Novelty remains unverified", rendered)
        self.assertIn("proposed adaptation", rendered.lower())
        self.assertIn("Proposed experimental target, not a published result", rendered)
        self.assertIn("No suitable verified dataset record was found.", rendered)

    def test_empty_retrieval_drops_fabricated_literature_rows(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        rendered = apply_deterministic_facts(
            "## Research Problem\n\nEstimate the target.\n\n"
            "## Existing literature\n\n"
            "| Paper | DOI | Year | Method | Metric | Value |\n"
            "| --- | --- | --- | --- | --- | --- |\n"
            "| Invented canopy network | 10.9999/fake.doi | 2024 | CNN | RMSE | 1.2 |\n",
            intent,
            [],
        )
        self.assertNotIn("Invented canopy network", rendered)
        self.assertNotIn("10.9999/fake.doi", rendered)
        self.assertIn("Directly relevant literature was not retrieved", rendered)


class DatasetSecurityTests(unittest.TestCase):
    def tearDown(self) -> None:
        set_dataset_record_fetcher(None)

    def test_untrusted_metadata_is_escaped_in_every_rendered_field(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        payload = "[click](https://evil.example/phish) ![x](https://evil.example/p.png) <img src=x> **bold**"

        def fetcher(query: str) -> list[dict[str, str]]:
            return [
                {
                    "name": f"Foliar anthocyanin canopy {payload}",
                    "url": "https://zenodo.org/records/12345",
                    "identifier": payload,
                    "license": payload,
                    "authors": payload,
                    "description": f"Canopy photographs labeled with foliar anthocyanin. {payload}",
                    "labels": payload,
                }
            ]

        set_dataset_record_fetcher(fetcher)
        rendered = render_verified_datasets(intent)
        self.assertIn("https://zenodo.org/records/12345", rendered)
        self.assertNotIn("[click](https://evil.example/phish)", rendered)
        self.assertNotIn("![x](https://evil.example/p.png)", rendered)
        self.assertNotIn("<img src=x>", rendered)
        self.assertNotIn("**bold**", rendered)
        self.assertIn(escape_untrusted_markdown(payload), rendered)
        self.assertIn("authors:", rendered)

    def test_untrusted_record_urls_are_rejected(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        bad_urls = [
            "https://evil.example/steal",
            "http://zenodo.org/records/12345",
            "https://zenodo.org.evil.example/records/12345",
            "https://zenodo.org/",
            "javascript:alert(1)",
            "https://user:pass@zenodo.org/records/12345",
        ]
        for url in bad_urls:
            self.assertIsNone(validated_dataset_record_url(url), url)

        def fetcher(query: str) -> list[dict[str, str]]:
            return [
                {
                    "name": "Foliar anthocyanin canopy photograph records",
                    "url": url,
                    "description": "Canopy photographs labeled with foliar anthocyanin.",
                }
                for url in bad_urls
            ]

        set_dataset_record_fetcher(fetcher)
        self.assertEqual(lookup_dataset_records(intent), [])
        rendered = render_verified_datasets(intent)
        self.assertIn("No suitable verified dataset record was found.", rendered)
        self.assertNotIn("evil.example", rendered)
        self.assertNotIn("[status=verified_record", rendered)

    def test_valid_zenodo_record_url_remains_usable(self) -> None:
        self.assertEqual(
            validated_dataset_record_url("https://zenodo.org/records/12345"),
            "https://zenodo.org/records/12345",
        )
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)

        def fetcher(query: str) -> list[dict[str, str]]:
            return [
                {
                    "name": "Foliar anthocyanin canopy photograph records",
                    "url": "https://zenodo.org/records/12345",
                    "identifier": "12345",
                    "license": "cc-by-4.0",
                    "description": "Canopy photographs labeled with foliar anthocyanin.",
                    "labels": "anthocyanin, canopy",
                }
            ]

        set_dataset_record_fetcher(fetcher)
        records = lookup_dataset_records(intent)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["verification_status"], "verified_record")
        self.assertTrue(records[0]["url_validated"])
        self.assertTrue(records[0]["metadata_checked"])
        rendered = render_verified_datasets(intent)
        self.assertIn("https://zenodo.org/records/12345", rendered)
        self.assertIn("[status=verified_record", rendered)

    def test_retrieved_record_is_not_verified_before_checks(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)

        def fetcher(query: str) -> list[dict[str, str]]:
            return [
                {
                    "name": "Foliar anthocyanin canopy photograph records",
                    "url": "https://evil.example/records/1",
                    "description": "Canopy photographs labeled with foliar anthocyanin.",
                    "verification_status": "verified_record",
                },
                {
                    "name": "Unrelated particle physics tables",
                    "url": "https://zenodo.org/records/999",
                    "description": "Collider event counts.",
                    "verification_status": "verified_record",
                },
            ]

        set_dataset_record_fetcher(fetcher)
        self.assertEqual(lookup_dataset_records(intent), [])
        rendered = render_verified_datasets(intent)
        self.assertNotIn("[status=verified_record", rendered)
        self.assertNotIn("evil.example", rendered)

    def test_failed_dataset_lookup_is_not_cached(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        calls = {"n": 0}

        def fetcher(query: str) -> list[dict[str, str]]:
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("zenodo unavailable")
            return [
                {
                    "name": "Foliar anthocyanin canopy photograph records",
                    "url": "https://zenodo.org/records/12345",
                    "description": "Canopy photographs labeled with foliar anthocyanin.",
                }
            ]

        set_dataset_record_fetcher(fetcher)
        self.assertEqual(lookup_dataset_records(intent), [])
        recovered = lookup_dataset_records(intent)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(recovered[0]["url"], "https://zenodo.org/records/12345")

    def test_failed_zenodo_http_lookup_is_not_cached(self) -> None:
        intent = parse_research_intent(ANTHOCYANIN_PROMPT)
        calls = {"n": 0}
        original = dataset_module._zenodo_records
        original_live = dataset_module._live_dataset_lookup_enabled

        def fake_zenodo(query: str):
            calls["n"] += 1
            if calls["n"] == 1:
                return None
            return [
                {
                    "name": "Foliar anthocyanin canopy photograph records",
                    "url": "https://zenodo.org/records/12345",
                    "description": "Canopy photographs labeled with foliar anthocyanin.",
                    "resource_type": "dataset",
                }
            ]

        dataset_module._zenodo_records = fake_zenodo
        dataset_module._live_dataset_lookup_enabled = lambda: True
        set_dataset_record_fetcher(None)
        try:
            self.assertEqual(lookup_dataset_records(intent), [])
            recovered = lookup_dataset_records(intent)
        finally:
            dataset_module._zenodo_records = original
            dataset_module._live_dataset_lookup_enabled = original_live
        self.assertEqual(calls["n"], 2)
        self.assertEqual(recovered[0]["url"], "https://zenodo.org/records/12345")


if __name__ == "__main__":
    unittest.main()
