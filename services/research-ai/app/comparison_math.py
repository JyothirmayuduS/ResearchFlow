"""Bounded exact binary-classifier comparison from user-supplied counts.

Supports named model blocks with explicit confusion counts, or a shared cohort
and explicit true detections/false alarms. No inference from rates, ambiguous
units or missing counts. Domain nouns are not enumerated.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
import re

_LABEL = re.compile(r"\b((?:model|classifier|system)\s+[A-Za-z0-9]{1,12})\s*(?=[:=]|\b(?:has|detects|identifies|correctly|reports|flags|produces)\b)", re.I)
_INT = r"(?:\d{1,3}(?:,\d{3})+|\d{1,12})(?!\w|[.,]\d)"
_TOTAL = re.compile(rf"\b(?P<n>{_INT})\s+(?:samples?|items?|records?|instances?|observations?|cases?|examples?|products?|images?|events?)\s*[,;]?\s*(?:of which|including|with)\s+(?P<p>{_INT})\b\s+(?:(?:are|were)\s+)?(?P<positive>[A-Za-z][A-Za-z-]*)", re.I)
_COUNT = re.compile(rf"\b(TP|FP|FN|TN)\s*[:=]\s*({_INT})",re.I)
_TRUE = re.compile(rf"\b(?:detects|identifies|correctly flags|correctly identifies|correctly detects)\s+({_INT})\b",re.I)
_FALSE = re.compile(rf"\b(?:incorrectly flags|incorrectly identifies|falsely flags|falsely identifies|false alarms\s*[:=]|false positives\s*[:=])\s*(?:only\s+)?({_INT})\b",re.I)
_REQUEST = re.compile(r"\b(?:calculate|compute|find|compare|work out|what (?:is|are))\b",re.I)
_METRIC_NAMES = {"precision": r"precision", "recall":r"recall|sensitivity", "f1":r"f1(?:[- ]score)?", "accuracy":r"(?<!balanced )accuracy", "balanced_accuracy":r"balanced\s+accuracy", "specificity":r"specificity"}
_MONEY = r"(?P<currency>₹|\$|€|£|INR\s*|USD\s*|EUR\s*|GBP\s*)?\s*(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d{1,12})(?:\.\d{1,2})?)(?!\w|[.,]\d)"
_FN_COST = re.compile(rf"\b(?:missed\s+[\w-]+|false negatives?)\s+(?:each\s+)?costs?\s+{_MONEY}",re.I)
_FP_COST = re.compile(rf"\b(?:false alarms?|false positives?)\s+(?:each\s+)?costs?\s+{_MONEY}",re.I)
_COST_REQUEST = re.compile(r"\b(?:costs?|penalt(?:y|ies))\b",re.I)
def _integer(s): return int(s.replace(",",""))
def _ratio(n,d): return Fraction(n,d) if d else None
def _currency(s):
    s=(s or "").strip().upper()
    return {"INR":"₹","USD":"$","EUR":"€","GBP":"£"}.get(s,s)

@dataclass(frozen=True)
class Matrix:
    label: str
    tp: int
    fp: int
    fn: int
    tn: int

    def metrics(self):
        recall,specificity=_ratio(self.tp,self.tp+self.fn),_ratio(self.tn,self.tn+self.fp)
        return {"precision":_ratio(self.tp,self.tp+self.fp),"recall":recall,
                "f1":_ratio(2*self.tp,2*self.tp+self.fp+self.fn),
                "accuracy":_ratio(self.tp+self.tn,self.tp+self.fp+self.fn+self.tn),
                "balanced_accuracy":(recall+specificity)/2 if recall is not None and specificity is not None else None,
                "specificity":specificity}

@dataclass(frozen=True)
class Comparison:
    matrices: tuple[Matrix,...]
    requested: tuple[str,...]
    costs: tuple[Fraction,Fraction] | None
    currency: str = ""

    def total_cost(self,m):
        return m.fn*self.costs[0]+m.fp*self.costs[1] if self.costs else None

    def expected(self):
        out={}
        for m in self.matrices:
            out.update({f"{m.label.lower()}.{k}":v for k,v in m.metrics().items()})
            if self.costs: out[f"{m.label.lower()}.total_cost"]=self.total_cost(m)
        return out

    def required(self):
        return {f"{m.label.lower()}.{k}" for m in self.matrices for k in (*self.requested, *(("total_cost",) if self.costs else ()))}

def parse_comparison(question):
    q=re.sub(r"[*_`]", "", question)
    req=_REQUEST.search(q)
    if not req: return None
    requested=tuple(k for k,p in _METRIC_NAMES.items() if re.search(rf"\b(?:{p})\b",q[req.start():],re.I))
    if not requested: return None
    labels=list(_LABEL.finditer(q))
    if not 2<=len(labels)<=8 or len({m[1].lower() for m in labels})!=len(labels): return None
    shared=list(_TOTAL.finditer(q))
    if len(shared)>1: return None
    cohort=tuple(_integer(shared[0][k]) for k in ("n","p")) if shared else None
    if cohort and not 0<cohort[1]<=cohort[0]: return None
    matrices=[]
    for i,m in enumerate(labels):
        block=q[m.end():labels[i+1].start() if i+1<len(labels) else len(q)]
        block=block.split("\n\n")[0]
        counts=list(_COUNT.finditer(block))
        if counts:
            if len(counts)!=4 or set(x[1].upper() for x in counts)!={"TP","FP","FN","TN"}: return None
            if len(re.findall(r"\b(?:TP|FP|FN|TN)\s*[:=]",block,re.I))!=4: return None
            c={x[1].upper():_integer(x[2]) for x in counts}
            matrix=Matrix(m[1],*(c[k] for k in ("TP","FP","FN","TN")))
        elif cohort:
            # The detection/false alarm clauses must belong to the same named model.
            # Do not infer false positives from a bare number or an unspecified error.
            true=list(_TRUE.finditer(block)); false=list(_FALSE.finditer(block))
            if len(true)!=1 or len(false)!=1: return None
            # The count must explicitly refer to the cohort's positive class,
            # not the total number of alerts or correctly classified negatives.
            positive = shared[0]["positive"]
            tail = block[true[0].end():false[0].start()]
            if not re.match(rf"\s+(?:{re.escape(positive)}|true positives?)\b",tail,re.I): return None
            tp,fp=_integer(true[0][1]),_integer(false[0][1])
            n,p=cohort
            if tp>p or fp>n-p: return None
            matrix=Matrix(m[1],tp,fp,p-tp,n-p-fp)
        else: return None
        if sum((matrix.tp,matrix.fp,matrix.fn,matrix.tn))<=0: return None
        if cohort and (matrix.tp+matrix.fn!=cohort[1] or matrix.tp+matrix.fp+matrix.fn+matrix.tn!=cohort[0]): return None
        matrices.append(matrix)
    # Require same class totals for a head-to-head common-cohort comparison.
    if len({(m.tp+m.fn,m.tn+m.fp) for m in matrices})!=1: return None
    fn,fp=list(_FN_COST.finditer(q)),list(_FP_COST.finditer(q))
    costs=None; currency=""
    if _COST_REQUEST.search(q):
        if len(fn)!=1 or len(fp)!=1: return None
        currency=_currency(fn[0]["currency"])
        if currency!=_currency(fp[0]["currency"]): return None
        costs=tuple(Fraction(x["amount"].replace(",","")) for x in (fn[0],fp[0]))
    return Comparison(tuple(matrices),requested,costs,currency)

def _display(v):
    return "undefined" if v is None else f"{float(v):.6f}"

def _money(v,symbol):
    # Exact decimal amounts (inputs have at most two decimal places).
    whole,rem=divmod(v.numerator*100,v.denominator)
    assert rem==0
    return f"{symbol}{whole//100:,}.{whole%100:02d}"

def render_comparison(c):
    names={"precision":"Precision","recall":"Recall","f1":"F1","accuracy":"Accuracy","balanced_accuracy":"Balanced accuracy","specificity":"Specificity"}
    lines=["Computed directly from your supplied counts (ratios are rounded to six decimal places)."]
    for m in c.matrices:
        lines += ["",f"### {m.label}",f"TP={m.tp}, FP={m.fp}, FN={m.fn}, TN={m.tn}."]
        formulas={"precision":f"{m.tp}/{m.tp+m.fp}","recall":f"{m.tp}/{m.tp+m.fn}",
                  "f1":f"{2*m.tp}/{2*m.tp+m.fp+m.fn}","accuracy":f"{m.tp+m.tn}/{m.tp+m.fp+m.fn+m.tn}",
                  "specificity":f"{m.tn}/{m.tn+m.fp}",
                  "balanced_accuracy":f"({m.tp}/{m.tp+m.fn} + {m.tn}/{m.tn+m.fp})/2"}
        for k in c.requested:
            v=m.metrics()[k]
            lines.append(f"- {names[k]}: {_display(v)}" + (f" (formula: {formulas[k]})" if v is not None else " (zero denominator)"))
        if c.costs:
            lines.append(f"- Total cost: {_money(c.total_cost(m),c.currency)} (formula: {m.fn} × {_money(c.costs[0],c.currency)} + {m.fp} × {_money(c.costs[1],c.currency)}).")
    if c.costs:
        minimum=min(c.total_cost(m) for m in c.matrices)
        best=[m.label for m in c.matrices if c.total_cost(m)==minimum]
        lines += ["",f"**Lowest estimated error cost: {', '.join(best)}.** Choose according to these supplied per-error costs and this evaluation cohort."]
    else:
        lines += ["","No universal winner follows from accuracy alone; choose according to the relative cost of misses and false alarms and the required operating point."]
    lines += ["","Accuracy counts correct predictions from both classes and can hide poor positive-class recall when negatives dominate. Balanced accuracy weights recall and specificity equally. These calculations do not establish generalization beyond the supplied cohort."]
    return "\n".join(lines)
