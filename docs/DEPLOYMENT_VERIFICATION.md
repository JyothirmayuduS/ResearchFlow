# Deployment verification and recovery

Use this checklist after a manual Vercel or Render deploy. This repository does not deploy production automatically, and this document does not change production environment variables.

Passing CI is not a substitute for this checklist.

## 1. Confirm the intended commit

1. Note the git SHA you intended to ship.
2. In Vercel, open the production deployment and confirm the commit SHA matches.
3. In Render, open the research-ai service event and confirm the deployed commit SHA matches.

If the SHA does not match, stop. Do not continue the rest of the checklist against the wrong build.

## 2. Check frontend availability

1. Open `https://researchflow-nine.vercel.app`.
2. Confirm the marketing page loads.
3. Open `/login` and confirm the auth page loads.
4. Sign in with a dedicated non-production account if you need to inspect authenticated pages.

Do not use real student projects for destructive checks.

## 3. Check backend health

Public liveness:

```bash
curl -sS "$RESEARCH_AI_URL/health"
```

Confirm:

- HTTP 200 and `"status":"ok"` and `"process":"up"`
- `"service_auth":"configured"`
- `"ai_mode"` is `live` in production
- `"provider_keys_configured"` reflects whether keys exist
- `"provider_availability":"unverified"`

`live_ready=yes` or a configured provider key means a key is present. It does **not** prove that a provider or model can complete a request.

Optional authenticated diagnostic, at most once every 30 seconds:

```bash
curl -sS -H "Authorization: Bearer $RESEARCH_AI_SERVICE_TOKEN" \
  "$RESEARCH_AI_URL/v1/diagnostics/providers"
```

This calls vendor **models-list** endpoints with a short timeout. `api_reachable` means the vendor accepted the key for that probe. It is still not proof that a chat completion will succeed. The response must not contain API keys or the service token.

Also confirm an unauthenticated `POST /v1/idea/chat` returns 401.

## 4. Verify server-side environment configuration

Check names only. Do not paste secret values into tickets, logs, or chat.

Vercel production should have:

- `NEXT_PUBLIC_SUPABASE_URL`
- `NEXT_PUBLIC_SUPABASE_ANON_KEY`
- `NEXT_PUBLIC_SITE_URL`
- `RESEARCH_AI_URL`
- `RESEARCH_AI_SERVICE_TOKEN`
- `RESEARCH_AI_FETCH_TIMEOUT_MS` (optional; default `240000`, maximum `290000`)

Render / FastAPI should have:

- `RESEARCH_AI_SERVICE_TOKEN` matching Vercel
- `AI_MODE=live`
- `ORCHESTRATION_MODE=debate`
- at least one provider key (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN`, or paid keys)

Never put provider keys on Vercel. Never prefix server secrets with `NEXT_PUBLIC_`.

## 5. Safe authenticated live AI smoke test

1. Sign in with a dedicated test account.
2. Open Idea Analyst on a non-sensitive test project.
3. Send one short coaching question.
4. Confirm the reply is live coaching, not fixture text.
5. Confirm the UI does not show an authentication or configuration error.

Do not paste production tokens into the browser or into CI logs.

Local fixture smoke remains:

```bash
cd services/research-ai
./scripts/smoke_fixture.sh
```

Live smoke against a host you control:

```bash
cd services/research-ai
./scripts/smoke_live.sh
```

## 6. Check logs for unexpected failures

In Vercel and Render logs, look for structured `research_ai_request` events. Useful fields:

- `request_id`
- `request_type`
- `provider`
- `model`
- `latency_ms`
- `success`
- `failure_category`
- `fallback_attempts`

Failure categories include `auth`, `rate_limit`, `timeout`, `unavailable`, `invalid_response`, `not_configured`, and `quota`.

Logs must not contain API keys, service tokens, Authorization headers, or student research text. If a secret appears in logs, rotate that secret and treat the deploy as failed.

## 7. When rollback is appropriate

Rollback is a manual operator action. This repository does not perform destructive rollback.

Consider rolling back the Vercel and/or Render deploy when:

- the production commit SHA is wrong
- `/health` is down or `service_auth=missing` after a deploy that should have secrets
- unauthenticated `/v1/idea/*` is no longer 401
- signed-in Idea Analyst returns fixture text or a hard configuration failure that the previous deploy did not have
- logs show a new auth, timeout, or 5xx spike caused by the deploy
- Stage 4 isolation behavior regresses

Do **not** roll back by disabling RLS, dropping Stage 4 triggers, or applying destructive database changes. Database rollback is a separate, reviewed operation described in `docs/APPLICATION_SECURITY.md`.

After a rollback, repeat sections 1–6 against the restored commit.
