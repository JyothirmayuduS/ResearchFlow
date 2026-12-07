# research-ai (Stage 2)

FastAPI service hosting **one** Idea Analyst module:

- `POST /v1/idea/clarify`
- `POST /v1/idea/brief`
- `POST /v1/idea/questions`
- `GET /health`

## Local run

```bash
cd services/research-ai
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export RESEARCH_AI_SERVICE_TOKEN=dev-token
uvicorn app.main:app --reload --port 8000
```

Point the Next.js app at it:

```bash
RESEARCH_AI_URL=http://localhost:8000
RESEARCH_AI_SERVICE_TOKEN=dev-token
```

If `RESEARCH_AI_URL` is unset, the Next.js orchestrator uses a deterministic fixture Idea Analyst so UI can be developed offline.

v1 returns structured fixture-quality outputs (same contracts as the Next fixture). Wire a real LLM provider behind `idea_analyst.py` without changing the HTTP contracts.
