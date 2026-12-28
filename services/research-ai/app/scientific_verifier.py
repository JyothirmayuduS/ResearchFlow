"""Generalized scientific reasoning verification checks.

Extends response verification beyond citation checking to catch methodological,
statistical, causal, metric, and evidence-lifecycle errors across arbitrary
scientific disciplines without hardcoded domain boundaries.
"""

from __future__ import annotations

import re
from typing import Any

from .doi_verify import normalize_doi
from .claim_screen import causal_overclaim
from .source_claim_scope import extract_source_question, numeric_source_draft_issue
from .numeric_verifier import NumericReview
from .retrieval_intelligence import EvidencePackage

# 1. Threshold vs ranking-metric fallacy:
# Changing a decision threshold moves a classifier along its precision-recall
# or ROC curve, but NEVER changes ranking-only integrals (PR-AUC, ROC-AUC,
# AUROC, average precision) when underlying prediction scores are unchanged.
_THRESHOLD_RANKING_FALLACY_RE = re.compile(
    r"(?:(?:chang|adjust|tun|optimiz|shift|lower|rais|mov)(?:e|es|ed|ing)?\s+"
    r"(?:the\s+|a\s+)?(?:classification\s+|decision\s+|probability\s+)?threshold(?:[^.?!;\n]|(?<=\d)\.(?=\d)){0,80}"
    r"(?:improv|increas|boost|rais|maxim|optimiz)(?:e|es|ed|ing)?\s+"
    r"(?:the\s+)?(?:pr[- ]?auc|roc[- ]?auc|auroc|auprc|area under the (?:roc|precision[- ]recall) curve|average precision))"
    r"|(?:(?:pr[- ]?auc|roc[- ]?auc|auroc|auprc)[^.?!;\n]{0,50}"
    r"(?:improv|increas|boost)(?:e|es|ed|ing)?\s+(?:by|via|through|when)\s+"
    r"(?:just\s+|only\s+|simply\s+)?(?:chang|adjust|tun|shift)(?:e|ing)?\s+(?:the\s+)?threshold)",
    re.I,
)
_THRESHOLD_CAVEAT_RE = re.compile(
    r"\b(?:does\s+not|doesn't|won't|will\s+not|cannot|can't|unchanged|threshold[- ]independent|threshold[- ]invariant|same\s+ranking|scores?\s+change)\b",
    re.I,
)

# 3. Accuracy alone endorsed on severely imbalanced classification.
_IMBALANCED_ACCURACY_RE = re.compile(
    r"\b(?:severely|highly|heavily|extremely)\s+imbalanced\b[^.?!\n]{0,80}"
    r"\b(?:use|report|rely\s+on|optimize|evaluate\s+with)\s+(?:only\s+)?(?:overall\s+|plain\s+)?accuracy\b",
    re.I,
)

# 4. Incompatible metric comparison (e.g. directly equating RMSE and MAE, or R2 and F1).
_INCOMPATIBLE_METRIC_RE = re.compile(
    r"\b(?:rmse|mean\s+squared\s+error|mse)\s+(?:is\s+directly\s+comparable\s+to|equals?|is\s+the\s+same\s+as)\s+(?:mae|f1|accuracy|r2|r²)\b"
    r"|\b(?:f1|accuracy|roc[- ]?auc)\s+(?:is\s+directly\s+comparable\s+to|equals?|is\s+the\s+same\s+as)\s+(?:rmse|mae|mape)\b",
    re.I,
)

# 5. Unjustified mandatory statistical test claims (paired t-test without checking assumptions).
_STAT_TEST_OVERCLAIM_RE = re.compile(
    r"\b(?:always\s+use|just\s+use|simply\s+run)\s+(?:a\s+)?(?:paired\s+|student'?s?\s+)?t[- ]?test\b[^.?!\n]{0,80}"
    r"(?:\bnon[- ]normal\b|\bordinal\b|\bmultiple\s+comparisons?\b|\bmore\s+than\s+two\s+groups?\b)?",
    re.I,
)
_STAT_CAVEAT_RE = re.compile(
    r"\b(?:normality|wilcoxon|mann[- ]whitney|non[- ]parametric|bonferroni|holm|correction|assumptions?|power\s+analysis|check\s+(?:whether|if))\b",
    re.I,
)

# 6. Classification metric used directly on a continuous regression target without binarization caveat.
_TASK_METRIC_MISMATCH_RE = re.compile(
    r"\b(?:continuous\s+regression|regression\s+task|predict(?:ing)?\s+continuous\s+values?)\b[^.?!\n]{0,90}"
    r"\b(?:evaluate\s+with|measure\s+using|report\s+only|optimize)\s+(?:classification\s+)?(?:accuracy|f1[- ]score|roc[- ]?auc|pr[- ]?auc)\b",
    re.I,
)
_BINARIZATION_CAVEAT_RE = re.compile(r"\b(?:binariz|threshold(?:ed|ing)|discretiz|not\s+appropriate|instead\s+use|mae|rmse)\b", re.I)

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\])>,;\"'`]+)", re.I)

# 8. Unsupported published/baseline numeric claims not grounded in accepted evidence.
_BASELINE_OR_PUBLISHED_PCT_RE = re.compile(
    r"(?:(?:published|reported|prior|existing|benchmark|baseline|literature|hits?|achieves?|attains?|reaches?|reports?)\s+"
    r"(?:an?\s+)?(?:accuracy|f1|precision|recall|roc[- ]?auc|pr[- ]?auc|auroc|auc|r2|r²)?\s*(?:of|at|around|is|was|=|:|~|≈)?\s*"
    r"(?P<val>\d+(?:\.\d+)?)\s*%)"
    r"|(?:~(?P<tilde_val>\d+(?:\.\d+)?)\s*%\s*(?:to\s*~?\d+(?:\.\d+)?\s*%)?\s*(?:accuracy|f1|recall|precision|auc)?)",
    re.I,
)
_UNGROUNDED_DECIMAL_METRIC_RE = re.compile(
    r"\b(?:precision|recall|f1(?:-score)?|roc[- ]?auc|pr[- ]?auc|auroc|auprc|r2|r²|rmse|mae|mape)\s*"
    r"(?:of|at|around|is|was|=|:|~|≈)+\s*(?P<dval>0?\.\d{2,4}|\d+\.\d{1,4})\b",
    re.I,
)
_HYPOTHETICAL_MARKER_RE = re.compile(
    r"\b(?:hypothes|target|example|illustrative|placeholder|rough|if you|for instance|e\.g\.|goal|aim\s+for|aspirational|unverified|coaching\s+target)\b",
    re.I,
)

# 9. Common method tokens for contradictory method-metric attribution checks.
_COMMON_METHOD_RE = re.compile(
    r"\b(random\s+forests?|xgboost|lightgbm|catboost|decision\s+trees?|logistic\s+regression|"
    r"linear\s+regression|support\s+vector(?:\s+machines?)?|svm|svr|k-?nn|k-?nearest|"
    r"neural\s+networks?|cnn|convolutional\s+neural\s+network|lstm|transformer|bert|"
    r"densenet\d*|resnet\d*|efficientnet\w*|autoencoder|naive\s+bayes|mlp)\b",
    re.I,
)

# 10. Unverified novelty claims when evidence pool is empty or sparse.
_UNVERIFIED_NOVELTY_RE = re.compile(
    r"(?:\bnovelty\s+claim\s*(?:\([^)]*\))?\s*:)"
    r"|(?:\b(?:first\s+to\s+(?:propose|apply|show|demonstrate|combine|study)|no\s+(?:prior|existing)\s+(?:work|study|studies|paper)\s+(?:has|exists?)|nobody\s+has\s+(?:done|studied|tried)|proven\s+novel)\b)",
    re.I,
)
_NOVELTY_HEDGE_RE = re.compile(
    r"\b(?:candidate|hypothesis|unverified|tentative|pending\s+literature|must\s+be\s+checked|not\s+yet\s+verified|cannot\s+confirm\s+novelty)\b",
    re.I,
)

# 11. Statistical proof/guarantee overclaims.
_STAT_GUARANTEE_RE = re.compile(
    r"\b(?:to\s+prove\s+[^.?!;\n]{0,60}(?:statistically\s+significant|accuracy\s+gain|improvement|superiority))"
    r"|(?:p\s*[<≤=]\s*0?\.\d+\s+proves?\b)"
    r"|(?:guarantees?\s+(?:statistical\s+)?significance\b)",
    re.I,
)

# Explicit recommendations that misuse the final test split. These narrow
# patterns do not infer whether an arbitrary protocol is leak-free.
_TEST_TUNING_RE = re.compile(
    r"(?:^|[;.!?]\s*|\band\s+)(?:then\s+)?(?:tune|fit|optimize|select|calibrate)\b"
    r"(?:(?!\b(?:then|evaluate|assess|report|measure|test)\b)[^,.!?;\n]){0,110}\b(?:on|using|with)\s+(?:the\s+)?(?:final\s+|held[- ]out\s+)?test\s+(?:set|split|data)\b",
    re.I | re.M,
)
_FULL_DATA_SAFE_RE = re.compile(
    r"\b(?:normaliz\w*|standardiz\w*|imput\w*|fit\w*\s+(?:a\s+)?scaler|feature selection)"
    r"[^.!?;\n]{0,70}\b(?:full|entire|whole)\s+dataset\b[^.!?;\n]{0,70}"
    r"\b(?:is|are)\s+(?:completely\s+)?(?:harmless|safe|leakage[- ]free)\b", re.I,
)

# 12. Missing-abstract-metric treated as opportunity/research gap.
_MISSING_ABSTRACT_GAP_RE = re.compile(
    r"(?:abstract\s+(?:lacks?|does\s+not\s+report|doesn't\s+report|has\s+no|omits?)\s+(?:quantitative\s+)?metrics?[^.?!\n]{0,90}(?:gap|opportunity|novel|establish\s+a\s+.*benchmark))",
    re.I,
)


def _normalize_num(raw: str) -> str:
    return (raw or "").strip().rstrip("%").replace(" ", "")


def _canonical_method_name(raw: str) -> str:
    low = re.sub(r"\s+", " ", (raw or "").strip().lower())
    if low.startswith("random forest"):
        return "random forest"
    if low.startswith("decision tree"):
        return "decision tree"
    if low in ("convolutional neural network", "cnn"):
        return "cnn"
    if low.startswith("support vector") or low in ("svm", "svr"):
        return "svm"
    if low.startswith("k-nn") or low.startswith("knn") or low.startswith("k-nearest"):
        return "knn"
    return low


def _build_evidence_value_map(evidence: EvidencePackage) -> tuple[set[str], dict[str, set[str]]]:
    """Return (all_verified_numeric_values, value -> set(canonical_allowed_methods))."""
    allowed_values: set[str] = set()
    value_methods: dict[str, set[str]] = {}
    for p in evidence.papers or []:
        for r in p.extracted_results or []:
            raw_val = str(r.get("value") or "")
            for num in re.findall(r"\d+(?:\.\d+)?", raw_val):
                nv = _normalize_num(num)
                if not nv:
                    continue
                allowed_values.add(nv)
                m = _canonical_method_name(str(r.get("method") or "unknown"))
                value_methods.setdefault(nv, set()).add(m)
    return allowed_values, value_methods


def run_scientific_reasoning_checks(
    reply: str,
    evidence: EvidencePackage,
    *,
    user_message: str = "",
    numeric: NumericReview | None = None,
) -> tuple[list[dict[str, str]], dict[str, bool]]:
    """Return (issue_dicts, check_booleans) for scientific reasoning integrity."""
    text = reply or ""
    issues: list[dict[str, str]] = []
    checks: dict[str, bool] = {}

    # 1. Threshold vs ranking metric fallacy.
    hit_thresh = False
    for m in _THRESHOLD_RANKING_FALLACY_RE.finditer(text):
        claim = m.group()
        if not _THRESHOLD_CAVEAT_RE.search(claim):
            hit_thresh = True
            break
    checks["threshold_ranking_consistency"] = not hit_thresh
    if hit_thresh:
        issues.append(
            {
                "code": "threshold_ranking_metric_fallacy",
                "severity": "major",
                "message": (
                    "Reply implies changing a classification threshold alone improves "
                    "a threshold-invariant ranking metric (e.g., PR-AUC / ROC-AUC) without "
                    "changing underlying prediction scores."
                ),
                "repair_hint": (
                    "Clarify that threshold tuning changes precision/recall/F1 at an operating "
                    "point, whereas PR-AUC/ROC-AUC depend on score ranking; monotonic calibration alone does not improve ranking."
                ),
            }
        )

    # 2. Correlation vs causation overclaim.
    hit_causal = causal_overclaim(text, user_message)
    checks["causal_validity"] = not hit_causal
    if hit_causal:
        issues.append(
            {
                "code": "invalid_causal_conclusion",
                "severity": "critical",
                "message": "Reply infers causation directly from correlation or observational data without caveat.",
                "repair_hint": "Distinguish association from causation and note confounding / identification assumptions.",
            }
        )

    # An explicit supplied excerpt is different from a retrieved paper. Match
    # literal source material; never treat an arbitrary number as evidence.
    scope_issue = numeric_source_draft_issue(text, extract_source_question(user_message))
    checks["supplied_source_numeric_grounding"] = scope_issue is None
    if scope_issue:
        issues.append({"code": "unbound_supplied_source_result", "severity": "critical",
                       "message": "Exact supplied-source answer failed: " + scope_issue,
                       "repair_hint": "Quote the exact source phrase on an Evidence: line, or state the requested result cannot be verified from the supplied excerpt. Do not infer scope from related numbers or claim the full paper omitted it."})

    # 3. Accuracy alone on severely imbalanced data.
    hit_imb = bool(_IMBALANCED_ACCURACY_RE.search(text))
    checks["imbalanced_metric_fit"] = not hit_imb
    if hit_imb:
        issues.append(
            {
                "code": "inappropriate_metric_imbalance",
                "severity": "major",
                "message": "Reply recommends plain accuracy alone for a severely imbalanced classification task.",
                "repair_hint": "Recommend PR-AUC, macro/minority F1, or recall/precision suited to the class imbalance.",
            }
        )

    # 4. Incompatible metric equivalence.
    hit_incompat = bool(_INCOMPATIBLE_METRIC_RE.search(text))
    checks["metric_compatibility"] = not hit_incompat
    if hit_incompat:
        issues.append(
            {
                "code": "incompatible_metric_comparison",
                "severity": "major",
                "message": "Reply treats incompatible metric families as directly equivalent.",
                "repair_hint": "Separate regression error metrics (RMSE/MAE/MAPE) from ranking/classification metrics (F1/AUC/accuracy).",
            }
        )

    # 5. Task-metric mismatch (classification metrics on continuous regression).
    hit_mismatch = False
    for m in _TASK_METRIC_MISMATCH_RE.finditer(text):
        # Limit caveat check to the same sentence so a later sentence mentioning RMSE
        # does not mask a mismatch in this sentence.
        left = text.rfind(".", 0, m.start())
        right = text.find(".", m.end())
        sentence_window = text[left + 1 : right if right != -1 else len(text)]
        if not _BINARIZATION_CAVEAT_RE.search(sentence_window):
            hit_mismatch = True
            break
    checks["task_metric_alignment"] = not hit_mismatch
    if hit_mismatch:
        issues.append(
            {
                "code": "task_metric_mismatch",
                "severity": "major",
                "message": "Reply recommends a classification/ranking metric for a continuous regression task without caveat.",
                "repair_hint": "Use regression metrics (MAE, RMSE, R², calibration) unless the task is explicitly binarized.",
            }
        )

    # 6. Unjustified statistical test recommendation.
    hit_stat = False
    for m in _STAT_TEST_OVERCLAIM_RE.finditer(text):
        window = text[max(0, m.start() - 60) : min(len(text), m.end() + 120)]
        if not _STAT_CAVEAT_RE.search(window):
            hit_stat = True
            break
    checks["statistical_test_validity"] = not hit_stat
    if hit_stat:
        issues.append(
            {
                "code": "unjustified_statistical_test",
                "severity": "minor",
                "message": "Reply prescribes a parametric t-test unconditionally without stating assumptions or alternatives.",
                "repair_hint": "Note test assumptions (pairing, distribution/sample size, multiple-comparison correction) and non-parametric alternatives when relevant.",
            }
        )

    # 7. Rejected evidence leakage (DOIs AND distinctive titles — fail-closed lifecycle).
    rejected_dois = {normalize_doi(d) for d in (evidence.rejected_dois or []) if d}
    leaked_rejected: list[str] = []
    if rejected_dois:
        for m in _DOI_RE.finditer(text):
            d = normalize_doi(m.group(1).rstrip("."))
            if d in rejected_dois and d not in leaked_rejected:
                leaked_rejected.append(d)
    leaked_titles: list[str] = []
    low_text = text.lower()
    for rt in evidence.rejected_titles or []:
        clean_rt = re.sub(r"\s+", " ", str(rt or "").strip().lower())
        if len(clean_rt) >= 25 and clean_rt[:48] in low_text:
            leaked_titles.append(rt[:80])
    checks["no_rejected_evidence_leak"] = len(leaked_rejected) == 0 and len(leaked_titles) == 0
    if leaked_rejected or leaked_titles:
        bits: list[str] = []
        if leaked_rejected:
            bits.append(f"DOI(s): {', '.join(leaked_rejected[:4])}")
        if leaked_titles:
            bits.append(f"title(s): {', '.join(leaked_titles[:2])}")
        issues.append(
            {
                "code": "rejected_evidence_leaked",
                "severity": "critical",
                "message": f"Previously rejected evidence reappeared in the final response ({'; '.join(bits)}).",
                "repair_hint": "Remove all rejected DOIs/titles and any claims or table rows referencing them.",
            }
        )

    # 8. Evidence-bound numerical claims & contradictory method-metric attribution.
    allowed_values, value_methods = _build_evidence_value_map(evidence)
    contradictory_attrs: list[str] = []
    for nv, methods_in_evidence in value_methods.items():
        if not nv or len(nv) < 2:
            continue
        # Only inspect numeric values containing a decimal or >=2 digits with %/unit context
        # to avoid false positives on small integers like "2" or "5".
        if "." not in nv and int(nv) < 10:
            continue
        pat = re.compile(rf"(?<!\d){re.escape(nv)}(?:\s*%)?(?!\d)")
        for m in pat.finditer(text):
            left = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start()))
            right_candidates = [idx for idx in (text.find(".", m.end()), text.find("\n", m.end())) if idx != -1]
            right = min(right_candidates) if right_candidates else len(text)
            sentence = text[left + 1 : right]
            # Ignore verbatim inventory lines that explicitly state method=unknown,
            # or cautionary warnings telling the reader NOT to attribute without full text.
            if re.search(r"\bmethod\s*=\s*unknown\b|\b(?:before\s+attributing|do\s+not\s+attribute|not\s+attributed|cannot\s+be\s+attributed)\b", sentence, re.I):
                continue
            # Full evidence method names take precedence over shorter tokens
            # nested inside them (e.g. an arbitrary compound architecture).
            # This is dynamic from the evidence, not another model-name alias list.
            matched_spans = []
            named_methods = set()
            for method in methods_in_evidence - {"unknown"}:
                for hit in re.finditer(rf"(?<!\w){re.escape(method)}(?!\w)", sentence, re.I):
                    named_methods.add(method)
                    matched_spans.append(hit.span())
            for hit in _COMMON_METHOD_RE.finditer(sentence):
                if not any(a <= hit.start() and hit.end() <= b for a,b in matched_spans):
                    named_methods.add(_canonical_method_name(hit.group()))

            if not named_methods:
                continue
            if methods_in_evidence == {"unknown"}:
                contradictory_attrs.append(f"{nv} attributed to {sorted(named_methods)[0]} (evidence: method=unknown)")
            elif not (named_methods & methods_in_evidence) and "unknown" not in methods_in_evidence:
                contradictory_attrs.append(
                    f"{nv} attributed to {sorted(named_methods)[0]} (evidence: {','.join(sorted(methods_in_evidence))})"
                )
    checks["method_metric_attribution_integrity"] = len(contradictory_attrs) == 0
    if contradictory_attrs:
        issues.append(
            {
                "code": "contradictory_method_attribution",
                "severity": "critical",
                "message": (
                    "Metric attribution contradicts extracted evidence: "
                    + "; ".join(contradictory_attrs[:3])
                ),
                "repair_hint": (
                    "Keep each extracted metric attached strictly to its evidence method label "
                    "(leave as 'method unknown in abstract — verify full text' when unspecified)."
                ),
            }
        )

    unsupported_nums: list[str] = []
    for m in _BASELINE_OR_PUBLISHED_PCT_RE.finditer(text):
        raw_num = m.group("val") or m.group("tilde_val") or ""
        nv = _normalize_num(raw_num)
        if not nv or nv in allowed_values:
            continue
        left = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start()))
        right_candidates = [idx for idx in (text.find(".", m.end()), text.find("\n", m.end())) if idx != -1]
        right = min(right_candidates) if right_candidates else len(text)
        sentence = text[left + 1 : right]
        if _HYPOTHETICAL_MARKER_RE.search(sentence):
            continue
        if nv not in unsupported_nums:
            unsupported_nums.append(f"{nv}%")
    for m in _UNGROUNDED_DECIMAL_METRIC_RE.finditer(text):
        nv = _normalize_num(m.group("dval") or "")
        if not nv or nv in allowed_values:
            continue
        left = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start()))
        right_candidates = [idx for idx in (text.find(".", m.end()), text.find("\n", m.end())) if idx != -1]
        right = min(right_candidates) if right_candidates else len(text)
        sentence = text[left + 1 : right]
        if _HYPOTHETICAL_MARKER_RE.search(sentence):
            continue
        # Only direct named metric assignments independently checked against
        # explicit user counts, never literature or baseline attribution.
        metric = re.match(r"precision|recall|f1(?:-score)?", m.group(0), re.I)
        key = metric.group().lower().split("-")[0] if metric else ""
        if (numeric and key and nv in numeric.matches.get(key, [])
                and not re.search(r"\b(?:published|reported|prior|existing|benchmark|baseline|literature|study|paper)\b", sentence, re.I)):
            continue
        if nv not in unsupported_nums:
            unsupported_nums.append(nv)
    checks["published_numeric_grounding"] = len(unsupported_nums) == 0
    if unsupported_nums:
        issues.append(
            {
                "code": "unsupported_published_metric",
                "severity": "major",
                "message": (
                    "Published/baseline percentage(s) not grounded in accepted retrieved evidence: "
                    + ", ".join(unsupported_nums[:4])
                ),
                "repair_hint": (
                    "Remove unverified baseline/published numbers or label them explicitly as "
                    "unknown/to-be-measured against a replicated baseline."
                ),
            }
        )

    # 9. Unverified novelty claims when literature pool is empty or sparse.
    hit_novelty = False
    if len(evidence.papers or []) < 2:
        for m in _UNVERIFIED_NOVELTY_RE.finditer(text):
            window = text[max(0, m.start() - 100) : min(len(text), m.end() + 140)]
            if not _NOVELTY_HEDGE_RE.search(window):
                hit_novelty = True
                break
    checks["novelty_claim_honesty"] = not hit_novelty
    if hit_novelty:
        issues.append(
            {
                "code": "unverified_novelty_claim",
                "severity": "major",
                "message": "Reply presents an unverified hypothesis as a confirmed/standalone novelty claim without sufficient comparable literature.",
                "repair_hint": "Label proposed contributions as tentative candidate hypotheses pending focused literature verification.",
            }
        )

    # 10. Statistical proof/guarantee overclaims.
    hit_stat_guarantee = bool(_STAT_GUARANTEE_RE.search(text))
    checks["no_statistical_guarantee"] = not hit_stat_guarantee
    if hit_stat_guarantee:
        issues.append(
            {
                "code": "statistical_guarantee_overclaim",
                "severity": "major",
                "message": "Reply claims a statistical test or p-value 'proves' significance or an accuracy gain.",
                "repair_hint": "State that statistical tests assess evidence against a null hypothesis (with effect sizes and confidence intervals), not proof.",
            }
        )

    leakage = bool(_FULL_DATA_SAFE_RE.search(text))
    for match in _TEST_TUNING_RE.finditer(text):
        # Explanations of why the quoted action is invalid are not advice.
        tail = text[match.end():].split("\n", 1)[0].split(".", 1)[0]
        prefix = re.split(r"[.!?;\n]", text[:match.start()])[-1]
        if re.search(r"\b(?:do not|don't|never|avoid)\b", prefix, re.I):
            continue
        if not re.search(r"\b(?:causes? leakage|leaks?|invalid|biases?|not recommended|is wrong|should be avoided)\b", tail, re.I):
            leakage = True
            break
    checks["test_split_independence"] = not leakage
    if leakage:
        issues.append({
            "code": "test_set_leakage_recommendation",
            "severity": "major",
            "message": "Reply explicitly recommends using final test data for fitting or model selection, or endorses full-dataset preprocessing before a split.",
            "repair_hint": "Fit preprocessing within training folds, tune only against validation data, and hold out the final test split until choices are frozen.",
        })

    # 11. Missing-abstract-metric framed as opportunity/gap.
    if _MISSING_ABSTRACT_GAP_RE.search(text):
        checks["no_missing_abstract_gap"] = False
        issues.append(
            {
                "code": "missing_metric_gap_fabrication",
                "severity": "major",
                "message": "Reply infers a research gap or benchmark opportunity solely because an abstract lacks quantitative metrics.",
                "repair_hint": "Do not treat missing abstract metrics as a research gap; note that full text must be verified.",
            }
        )
    else:
        checks["no_missing_abstract_gap"] = True

    return issues, checks
