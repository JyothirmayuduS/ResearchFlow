# Continuous integration

ResearchFlow CI is GitHub Actions workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). It runs on pull requests targeting `main` and on pushes to `main`.

Passing CI does **not** mean the application is production-ready.

## Jobs

### Frontend tests and build

1. Check out the repository.
2. Install Node 22 and restore the npm cache from `package-lock.json`.
3. `npm ci`
4. Start a local Postgres instance for `scripts/rls_isolation_test.py`.
5. `npm test` — Node unit tests plus local two-user RLS isolation.
6. `npx tsc --noEmit`
7. `npm run build`

The frontend job uses placeholder `NEXT_PUBLIC_*` values so the production build can compile. Those placeholders are not production secrets. Ordinary unit tests mock FastAPI and do not call live providers.

### Python research-ai tests

1. Check out the repository.
2. Install Python 3.12, matching `services/research-ai/Dockerfile`.
3. Restore the pip cache from `services/research-ai/requirements.txt`.
4. `pip install -r requirements.txt`
5. `python -m unittest discover -s tests -v`

This job sets `AI_MODE=fixture` and a dummy `RESEARCH_AI_SERVICE_TOKEN`. It does not need Groq, Gemini, OpenRouter, Hugging Face, OpenAI, or Anthropic keys. The v15.1 retrieval regression tests in `tests/test_reasoning_retrieval.py` stay in this suite.

## Required GitHub configuration

No repository secrets are required for CI.

Recommended branch protection for `main`:

- Require the `Frontend tests and build` check.
- Require the `Python research-ai tests` check.
- Do not require production API keys or a live Render/Vercel deploy for these checks.

The workflow has `contents: read` only. It does not deploy, and it does not print environment secrets.

GitHub Actions must also be allowed to start jobs on the repository owner account. If a job is marked failed with no runner assigned, no steps run, and an annotation such as “The job was not started because your account is locked due to a billing issue,” the workflow never executed. Unlock GitHub billing, then re-run the workflow. That failure is an account configuration problem, not a test or build failure.

## Local equivalent

```bash
npm ci
npm test
npx tsc --noEmit
npm run build

cd services/research-ai
python3 -m unittest discover -s tests -v
```

`npm test` needs a local Postgres server because the isolation suite creates a throwaway database.
