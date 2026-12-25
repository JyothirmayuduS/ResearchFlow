# Stage 5.7.4 — source passage coverage

Draft CPU-only development. No model parameters have changed.

The paper acquisition path previously selected the first eight body paragraphs,
which could omit the entire methods, results and limitations sections. The
selector now retains original paragraph indices and section paths, prioritizes
available substantive sections, and round-robins methods/results/discussion for
remaining capacity. Duplicate text and nested non-prose contexts are excluded.
Selection is bounded to eight exact whitespace-normalized paragraphs, each
40–1400 characters. Headings are heuristic navigation context, not factual
validation. Unknown structures still use bounded fallback selection. Numeric
leads remain review suggestions; no automatic metric binding or human approval.

## Actual XML development check

Europe PMC returned full-text XML for PMC12656263 (DOI
10.3390/s25226907), SHA-256
e4e10cc160e13bf44daf3827cf8a31e6873d7183ac3f4f4744b9b03801837dea.
The existing parser verified these identifiers and the article-level
CC BY 4.0 license URI. Selection returned eight passages: one background,
two methods, two results, two discussion, and one other. This confirms the
selector can reach substantive sections on one real JATS document.

The cloud's direct six-provider smoke had zero successful requests.
The separate public HTTP fetch above succeeded; Crossref also returned HTTP
200, but OpenAlex returned 429. The complete registered-source acquisition
and retraction screen did not run successfully. This document has **not**
been admitted into a candidate training bundle. No raw full text, private
benchmark, datasets or model weights are committed.

## Test

    python -m unittest discover -s tests -p 'test_stage574_passage_coverage.py' -v
    python -m unittest discover -s tests -p 'test_stage551_acquisition.py' -v
    python -m unittest discover -s tests

Source rights, family isolation, independent study and review gates remain
mandatory. Section-balanced sampling alone cannot prove scientific claim
support. This step does not establish a model improvement; it improves the
source-selection machinery used to prepare reviewable curriculum data.
