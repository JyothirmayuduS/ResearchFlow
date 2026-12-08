#!/usr/bin/env bash
# Live-mode smoke: requires at least one LLM key on the FastAPI host.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
TOKEN="${RESEARCH_AI_SERVICE_TOKEN:-dev-token}"
AUTH=(-H "Authorization: Bearer ${TOKEN}" -H "Content-Type: application/json")

if [[ -z "${GROQ_API_KEY:-}" && -z "${GEMINI_API_KEY:-}" && -z "${GOOGLE_API_KEY:-}" && -z "${OPENROUTER_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" && -z "${ANTHROPIC_API_KEY:-}" ]]; then
  echo "SKIP: no LLM API keys in environment (set GROQ_API_KEY and/or GEMINI_API_KEY for free-tier live smoke)."
  exit 0
fi

export AI_MODE=live

echo "== GET /health (expect cascade) =="
curl -fsS "${BASE_URL}/health" | tee /tmp/rf-live-health.json
python3 - <<'PY'
import json
h=json.load(open("/tmp/rf-live-health.json"))
assert h.get("ai_mode")=="live", h
c=h.get("cascade","")
assert c, "expected non-empty cascade when keys configured"
print("health ok cascade=", c)
PY

echo "== POST /v1/idea/clarify (live) =="
curl -fsS "${BASE_URL}/v1/idea/clarify" "${AUTH[@]}" \
  -d '{"raw_idea":"Evaluate spaced repetition for medical licensing exam prep","domain":"education","project_title":"Spaced Rep Med"}' \
  | tee /tmp/rf-live-clarify.json >/dev/null
python3 - <<'PY'
import json
d=json.load(open("/tmp/rf-live-clarify.json"))
meta=d.get("_meta") or {}
assert meta.get("provider") not in ("fixture", "", None), meta
assert d.get("output",{}).get("questions"), d
print("live clarify ok provider=", meta.get("provider"), "model=", meta.get("model"))
PY

echo "Live smoke passed."