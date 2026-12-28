# Research calculator UI (draft, stacked on stage-5.8/verified-math)

In the project Idea Analyst page, select **Research calculator** beside the
chat composer. Select the calculation, supply the values and units, inspect
them and check the confirmation box. Submit **Verify calculation**. The tool
shows a computed result, undefined case, invalid operands, or missing-input
guard separately from chat. You can copy the result; the tool itself does
not write chat history, project inputs, papers, or any other project record.

Supported operations are the explicit Stage 5.8 arithmetic contracts; users
no longer need to write JSON. The panel offers separate before/after values,
sample-size-weighted group rows, and standard error or standard deviation +
sample size for confidence intervals. A missing value is never silently
converted to zero. An input change clears the review checkbox and old result.

## Route and isolation

The server action validates the user's selected operands and explicit review,
requires a signed-in user, and checks that the project is readable using the
normal Supabase client and project RLS. It sends only the contract to the
dedicated authenticated `POST /v1/research-math` endpoint, not private
conversation history or project data. The service checks its token, bounds
the raw JSON request to 4096 bytes, accepts UTF-8 JSON only, rejects malformed
or nonfinite inputs, and runs the existing deterministic calculation utility.
The service does not depend on a configured generation model and it does not
make generation or retrieval requests. The existing model routes still
retain their prior authentication and production configuration rules.

The typed client checks the literal deterministic source, explicit
`model_used: false`, and matching operation. No model or fixture fallback
exists: a stale backend without the calculator route, malformed result, or
network failure is shown as unavailable, never as a verified answer.

## Validation and limits

- Python full service suite: 376 tests passed, including 6 new dedicated API
  tests and previous calculator/entrypoint regressions.
- Node full unit suite: 45 tests passed, including 11 new form-contract and
  strict endpoint client tests. The repository's separate PostgreSQL RLS
  isolation script could not execute in this environment because local psql
  and a running local Postgres instance were unavailable.
- TypeScript type check and full Next.js production build passed.
- HTTP roundtrip from the real TypeScript form serializer/client to local
  FastAPI passed for a 12→0% contrast and a missing-weight guard; the actual
  backend returned model_used=false and the correct result/guard.
- A local browser interaction attempt was blocked by isolated loopback
  connectivity. Browser UI interaction and authenticated project action
  against a real Supabase instance were not verified.

The calculator does not validate the measurements, units conversion,
sampling method or scientific validity. It does not automatically extract
numbers from arbitrary research questions. Users choose the operation and
confirm the inputs; this is a separate deterministic tool, not a new model
weight or a claim of broader natural-language model accuracy.

Draft only; no production deploy, merge, private dataset publication, new
paid service, or live project mutation.
