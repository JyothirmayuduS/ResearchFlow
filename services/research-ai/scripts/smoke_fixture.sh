#!/usr/bin/env bash
# Fixture-mode smoke: health + clarify / brief / questions.
# Usage: AI_MODE=fixture RESEARCH_AI_SERVICE_TOKEN=dev-token ./scripts/smoke_fixture.sh
# Expects uvicorn on BASE_URL (default http://127.0.0.1:8000).
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
TOKEN="${RESEARCH_AI_SERVICE_TOKEN:-dev-token}"
AUTH=(-H "Authorization: Bearer ${TOKEN}" -H "Content-Type: application/json")

echo "== GET /health =="
curl -fsS "${BASE_URL}/health" | tee /tmp/rf-health.json
echo
python3 - <<'PY'
import json
h=json.load(open("/tmp/rf-health.json"))
assert h.get("status")=="ok", h
assert h.get("ai_mode") in ("fixture","live"), h
print("health ok; ai_mode=", h.get("ai_mode"), "provider=", h.get("provider"))
PY

echo "== POST /v1/idea/clarify =="
curl -fsS "${BASE_URL}/v1/idea/clarify" "${AUTH[@]}" \
  -d '{"raw_idea":"Study how sleep affects student memory consolidation","domain":"cognitive science","project_title":"Sleep & Memory"}' \
  | tee /tmp/rf-clarify.json >/dev/null
python3 - <<'PY'
import json
d=json.load(open("/tmp/rf-clarify.json"))
assert "output" in d and "questions" in d["output"], d
assert "_meta" in d and d["_meta"].get("provider"), d
print("clarify ok; questions=", len(d["output"]["questions"]), "provider=", d["_meta"]["provider"])
PY

echo "== POST /v1/idea/brief =="
curl -fsS "${BASE_URL}/v1/idea/brief" "${AUTH[@]}" \
  -d '{"raw_idea":"Study how sleep affects student memory consolidation","domain":"cognitive science","answers":[{"question":"Population?","answer":"Undergraduates"},{"question":"Outcome?","answer":"Delayed recall"}]}' \
  | tee /tmp/rf-brief.json >/dev/null
python3 - <<'PY'
import json
d=json.load(open("/tmp/rf-brief.json"))
assert d.get("output",{}).get("body"), d
print("brief ok; title=", d["output"].get("title"), "provider=", d["_meta"]["provider"])
PY

python3 - <<'PY'
import json
d = json.load(open("/tmp/rf-brief.json"))
payload = {
    "brief_title": d["output"].get("title") or "Brief",
    "brief_body": d["output"]["body"],
}
json.dump(payload, open("/tmp/rf-questions-req.json", "w"))
PY

echo "== POST /v1/idea/questions =="
curl -fsS "${BASE_URL}/v1/idea/questions" "${AUTH[@]}" \
  -d @/tmp/rf-questions-req.json \
  | tee /tmp/rf-questions.json >/dev/null
python3 - <<'PY'
import json
d=json.load(open("/tmp/rf-questions.json"))
assert d.get("output",{}).get("questions"), d
print("questions ok; n=", len(d["output"]["questions"]), "provider=", d["_meta"]["provider"])
PY

echo "== 401 without token (if token configured) =="
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "${BASE_URL}/v1/idea/clarify" \
  -H "Content-Type: application/json" \
  -d '{"raw_idea":"x"}' || true)
if [[ -n "${TOKEN}" ]]; then
  test "$code" = "401" && echo "got 401 as expected" || echo "WARN: expected 401, got $code"
fi

echo "All fixture smoke checks passed."
