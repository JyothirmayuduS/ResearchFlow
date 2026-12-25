"""Offline section coverage tests; all snippets are invented unit fixtures."""
import unittest
import xml.etree.ElementTree as ET
from training.acquire_research import select_article_passages

class PassageCoverageTests(unittest.TestCase):
    def test_long_intro_cannot_displace_methods_results_limitations(self):
        intro = "".join(f"<p>Opening paragraph {i} contains generic context for this hypothetical study.</p>" for i in range(20))
        root = ET.fromstring(f"""<article><body>
          <sec sec-type="intro"><title>Introduction</title>{intro}</sec>
          <sec sec-type="methods"><title>Methods</title><p>Participants were assigned by an independent random procedure before training.</p></sec>
          <sec sec-type="results"><title>Results</title><p>The validation sample was held out from the development cohort.</p><p>The hypothetical classifier reported an accuracy of 90% on the final test cohort.</p></sec>
          <sec><title>Limitations</title><p>The study lacked external validation and its findings cannot establish generalizability.</p></sec>
         </body></article>""")
        rows = select_article_passages(root)
        self.assertLessEqual(len(rows), 8)
        self.assertTrue({"methods", "results", "discussion", "background"} <= {x["section_kind"] for x in rows})
        metric = next(x for x in rows if x["numeric_metric_leads"])
        self.assertEqual(metric["section_path"], ["Results"])
        self.assertEqual(metric["numeric_metric_leads"], ["accuracy of 90%"])
        self.assertEqual([x["paragraph_index"] for x in rows], sorted(x["paragraph_index"] for x in rows))

    def test_nested_and_duplicate_content(self):
        root = ET.fromstring("""<article><body><sec><title>Methods</title>
         <sec><title>Data collection</title><p>The training cohort was separate from the independently collected test cohort.</p>
         <p>The training cohort was separate from the independently collected test cohort.</p>
         <fig><caption><p>This image caption is not a body paragraph and must not be included in the snapshot.</p></caption></fig>
         </sec></sec></body></article>""")
        rows = select_article_passages(root)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["section_path"], ["Methods","Data collection"])
        self.assertEqual(rows[0]["section_kind"], "methods")

    def test_missing_body_and_limit(self):
        root = ET.fromstring("<article/>")
        self.assertEqual(select_article_passages(root), [])
        with self.assertRaises(ValueError):
            select_article_passages(root,limit=9)
