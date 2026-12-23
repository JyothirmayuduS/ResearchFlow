"""Generalized scientific reasoning verification checks.

Extends response verification beyond citation checking to catch methodological,
statistical, causal, metric, and evidence-lifecycle errors across arbitrary
scientific disciplines without hardcoded domain boundaries.
"""

from __future__ import annotations

import re
from typing import Any

from .doi_verify import normalize_doi
from .retrieval_intelligence import EvidencePackage

# 1. Threshold vs ranking-metric fallacy:
# Changing a decision threshold moves a classifier along its precision-recall
# or ROC curve, but NEVER changes ranking-only integrals (PR-AUC, ROC-AUC,
# AUROC, average precision) when underlying prediction scores are unchanged.
_THRESHOLD_RANKING_FALLACY_RE = re.compile(
    r"(?:(?:chang|adjust|tun|optimiz|shift|lower|rais|mov)(?:e|es|ed|ing)?\s+"
    r"(?:the\s+|a\s+)?(?:classification\s+|decision\s+|probability\s+)?threshold[^.?!;\n]{0,80}"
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

# 2. Correlation / observational data overclaimed as causation.
_CAUSAL_OVERCLAIM_RE = re.compile(
    r"\b(?:correlation|observational\s+(?:data|study|analysis)|association)\b[^.?!\n]{0,80}"
    r"\b(?:proves?|establishes?|confirms?|demonstrates?)\s+(?:that\s+)?[^.?!\n]{0,40}\bcaus(?:e|es|ed|ation|ality)\b",
    re.I,
)
_CAUSAL_CAVEAT_RE = re.compile(
    r"\b(?:does\s+not\s+(?:prove|establish|imply)\s+causation|cannot\s+infer\s+causation|confound(?:er|ing)|correlational\s+only)\b",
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

_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\])>,;\"']+)", re.I)


def run_scientific_reasoning_checks(
    reply: str,
    evidence: EvidencePackage,
) -> tuple[list[dict[str, str]], dict[str, bool]]:
    """Return (issue_dicts, check_booleans) for scientific reasoning integrity."""
    text = reply or ""
    issues: list[dict[str, str]] = []
    checks: dict[str, bool] = {}

    # 1. Threshold vs ranking metric fallacy.
    hit_thresh = False
    for m in _THRESHOLD_RANKING_FALLACY_RE.finditer(text):
        window = text[max(0, m.start() - 80) : min(len(text), m.end() + 120)]
        if not _THRESHOLD_CAVEAT_RE.search(window):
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
                    "point, whereas PR-AUC/ROC-AUC require better score ranking (model, features, or calibration)."
                ),
            }
        )

    # 2. Correlation vs causation overclaim.
    hit_causal = False
    for m in _CAUSAL_OVERCLAIM_RE.finditer(text):
        window = text[max(0, m.start() - 80) : min(len(text), m.end() + 120)]
        if not _CAUSAL_CAVEAT_RE.search(window):
            hit_causal = True
            break
    checks["causal_validity"] = not hit_causal
    if hit_causal:
        issues.append(
            {
                "code": "invalid_causal_conclusion",
                "severity": "major",
                "message": "Reply infers causation directly from correlation or observational data without caveat.",
                "repair_hint": "Distinguish association from causation and note confounding / identification assumptions.",
            }
        )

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

    # 7. Rejected evidence leakage (strict end-to-end evidence lifecycle).
    rejected_dois = {normalize_doi(d) for d in (evidence.rejected_dois or []) if d}
    leaked_rejected: list[str] = []
    if rejected_dois:
        for m in _DOI_RE.finditer(text):
            d = normalize_doi(m.group(1).rstrip("."))
            if d in rejected_dois and d not in leaked_rejected:
                leaked_rejected.append(d)
    checks["no_rejected_evidence_leak"] = len(leaked_rejected) == 0
    if leaked_rejected:
        issues.append(
            {
                "code": "rejected_evidence_leaked",
                "severity": "critical",
                "message": f"Previously rejected DOI(s) reappeared in the final response: {', '.join(leaked_rejected[:4])}.",
                "repair_hint": "Remove all rejected DOIs and any claims or table rows referencing them.",
            }
        )

    return issues, checks
