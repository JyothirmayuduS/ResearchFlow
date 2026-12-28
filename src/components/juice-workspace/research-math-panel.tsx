"use client";

import { useEffect, useId, useRef, useState, type FormEvent, type ChangeEvent, type ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import { calculateProjectResearchMath } from "@/lib/actions/research-math";
import { contractFromForm, type MathOperation, type ResearchMathResult } from "@/lib/research-math-contracts";

function ValueField({ name, label, type = "decimal", placeholder }: {
  name: string; label: string; type?: "decimal" | "count" | "unit"; placeholder?: string;
}) {
  // Strings preserve users' exact decimal operands (no JS floating-point conversion).
  return (
    <label className="gpt-math-field">
      <span>{label}</span>
      <input name={name} inputMode={type === "count" ? "numeric" : type === "decimal" ? "decimal" : "text"}
        maxLength={type === "count" ? 12 : type === "unit" ? 24 : 26}
        placeholder={placeholder} autoComplete="off" />
    </label>
  );
}

function MathFields({ children }: { children: ReactNode }) {
  return <div className="gpt-math-fields">{children}</div>;
}

const labels: Record<MathOperation, string> = {
  relative_change: "Relative percentage change",
  absolute_difference: "Signed percentage-point difference",
  both_changes: "Both changes (relative and percentage points)",
  pooled_mean: "Sample-size-weighted pooled mean",
  ci_halfwidth: "Confidence interval half-width",
};
const statusLabels: Record<ResearchMathResult["status"], string> = {
  computed: "Calculated from supplied values",
  undefined: "Undefined calculation",
  insufficient: "More information needed",
  invalid: "Check the calculation inputs",
};

export function ResearchMathPanel({ projectId, onClose }: { projectId: string; onClose: () => void }) {
  const titleId = useId();
  const operationRef = useRef<HTMLSelectElement>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const busyRef = useRef(false);
  const nextGroupId = useRef(3);
  const [operation, setOperation] = useState<MathOperation>("both_changes");
  const [method, setMethod] = useState<"normal" | "student_t">("normal");
  const [uncertainty, setUncertainty] = useState<"sd_n" | "se">("sd_n");
  const [groupIds, setGroupIds] = useState([1, 2]);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ResearchMathResult | null>(null);
  const [error, setError] = useState("");
  const [copyState, setCopyState] = useState("");

  useEffect(() => { operationRef.current?.focus(); }, []);

  function resetReview() {
    setConfirmed(false);
    setResult(null);
    setError("");
    setCopyState("");
  }

  function edited(event: ChangeEvent<HTMLFormElement>) {
    if (!(event.target instanceof HTMLInputElement) || event.target.name !== "confirm") resetReview();
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!confirmed || busyRef.current) return;
    let contract;
    try {
      contract = contractFromForm(new FormData(event.currentTarget));
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "Check the calculation fields.");
      return;
    }
    busyRef.current = true;
    setBusy(true);
    setError("");
    setResult(null);
    setCopyState("");
    try {
      const response = await calculateProjectResearchMath(projectId, contract, true);
      if (response.result) setResult(response.result);
      else setError(response.error || "No calculation was verified.");
    } catch {
      setError("Could not verify the calculation. No result was saved.");
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  }

  async function copyResult() {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(
        labels[operation] + "\n" + statusLabels[result.status] + "\n\n" + result.reply + "\n\n" + result.warnings.join("\n"),
      );
      setCopyState("Copied");
    } catch {
      setCopyState("Could not copy. You can select and copy the result.");
    }
  }

  return (
    <section className="gpt-math-panel" aria-labelledby={titleId}>
      <header className="gpt-math-header">
        <div>
          <h2 id={titleId}>Research calculator</h2>
          <p>Verify numbers independently of the AI. No model or web search.</p>
        </div>
        <button type="button" className="gpt-tool-btn" disabled={busy} onClick={onClose} aria-label="Close research calculator">Close</button>
      </header>
      <form ref={formRef} onSubmit={(event) => void submit(event)} onChange={edited} aria-busy={busy}>
        <fieldset disabled={busy}>
          <label className="gpt-math-field">
            <span>Calculation</span>
            <select name="operation" ref={operationRef} value={operation} onChange={(e) => setOperation(e.target.value as MathOperation)}>
              {Object.entries(labels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
            </select>
          </label>
          <div key={operation} className="gpt-math-body">
            {operation === "relative_change" || operation === "absolute_difference" || operation === "both_changes" ? (
              <>
                <p>Enter baseline (before) and after values, in the same unit. Percentage-point difference is signed after minus before. A zero baseline makes relative change undefined.</p>
                <MathFields>
                  <ValueField name="baseline" label={operation === "relative_change" ? "Baseline (before)" : "Baseline (%)"} placeholder="8" />
                  <ValueField name="after" label={operation === "relative_change" ? "After" : "After (%)"} placeholder="12" />
                  {operation === "relative_change" ? <ValueField name="unit" label="Same unit for both" type="unit" placeholder="% or mg/L" /> : null}
                </MathFields>
              </>
            ) : operation === "pooled_mean" ? (
              <>
                <p>Enter each nonoverlapping group’s sample size, mean and measurement unit. Missing sample sizes or different units cannot be combined.</p>
                {groupIds.map((id, index) => (
                  <fieldset key={id} className="gpt-math-group">
                    <legend>Group {index + 1}</legend>
                    <MathFields>
                      <ValueField name="group_n" label="Sample size" type="count" placeholder="10" />
                      <ValueField name="group_mean" label="Mean" placeholder="12" />
                      <ValueField name="group_unit" label="Measurement unit" type="unit" placeholder="mg/L" />
                    </MathFields>
                    {groupIds.length > 2 ? (
                      <button type="button" className="gpt-tool-btn" onClick={() => {
                        setGroupIds((ids) => ids.filter((item) => item !== id)); resetReview();
                      }} aria-label={"Remove group " + (index + 1)}>Remove group</button>
                    ) : null}
                  </fieldset>
                ))}
                <button type="button" className="gpt-tool-btn" disabled={groupIds.length >= 32} onClick={() => {
                  const id = nextGroupId.current++;
                  setGroupIds((ids) => [...ids, id]); resetReview();
                }}>+ Add group</button>
              </>
            ) : (
              <>
                <p>Two-sided interval half-width = critical value × standard error. Choose the method and uncertainty information you actually have.</p>
                <MathFields>
                  <label className="gpt-math-field">
                    <span>Interval method</span>
                    <select name="method" value={method} onChange={(e) => setMethod(e.target.value as typeof method)}>
                      <option value="normal">Normal approximation</option>
                      <option value="student_t">Student-t (supply critical value)</option>
                    </select>
                  </label>
                  <label className="gpt-math-field">
                    <span>Uncertainty provided</span>
                    <select name="uncertainty_kind" value={uncertainty} onChange={(e) => setUncertainty(e.target.value as typeof uncertainty)}>
                      <option value="sd_n">Standard deviation + sample size</option>
                      <option value="se">Standard error</option>
                    </select>
                  </label>
                  <ValueField name="confidence_pct" label="Confidence level (%)" placeholder="95" />
                  <ValueField name="unit" label="Measurement unit" type="unit" placeholder="mg/L" />
                  {uncertainty === "sd_n"
                    ? <ValueField key="sd" name="sd" label="Sample standard deviation" placeholder="6" />
                    : <ValueField key="se" name="se" label="Standard error" placeholder="0.5" />}
                  {uncertainty === "sd_n" || method === "student_t" ? <ValueField name="n" label="Sample size" type="count" placeholder="36" /> : null}
                  {method === "student_t" ? <ValueField name="critical_value" label="Two-sided t critical value (supplied)" placeholder="2.042" /> : null}
                </MathFields>
                {method === "student_t" ? <p>The calculator uses your stated t multiplier. It does not validate whether that multiplier fits your degrees of freedom.</p> : null}
              </>
            )}
          </div>
          <label className="gpt-math-confirm">
            <input name="confirm" type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
            <span>I inspected the inputs, units and method. Blank fields mean unknown, not zero.</span>
          </label>
          <button className="gpt-chip gpt-chip--primary" type="submit" disabled={!confirmed || busy}>
            {busy ? "Checking inputs…" : "Verify calculation"}
          </button>
          <p className="gpt-math-footnote">Only these typed operands go to the calculation service. This does not save or modify your chat.</p>
        </fieldset>
      </form>
      {error ? <p className="gpt-math-feedback" role="alert">{error}</p> : null}
      {result ? (
        <div className="gpt-math-feedback" role="status" aria-live="polite">
          <strong>{statusLabels[result.status]}</strong>
          <ReactMarkdown>{result.reply}</ReactMarkdown>
          <ul>{result.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
          <button type="button" className="gpt-tool-btn" onClick={() => void copyResult()}>Copy result</button>
          {copyState ? <span>{copyState}</span> : null}
        </div>
      ) : null}
    </section>
  );
}
