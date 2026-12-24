# Experimental website integration — ResearchFlow SFT v0.1

This phase restores custom-only routing from the older owned-checkpoint
branch into the current evaluation branch. It preserves the later
deterministic retrieval, arithmetic, response verification and conversation
changes. The current existing Next.js chat UI already calls
`/v1/idea/chat` through its server-side ResearchFlow API client, so it does
not need a new model selector or a client-side Hugging Face secret.

## Fast private test (no training or deployment)

A Hub repository is a weight artifact, not a running inference API.
The trained adapter is SFT-only, not a DPO-final checkpoint.
Use a fresh Kaggle GPU notebook, internet enabled, one T4 visible.
Do not use production logs, private user data, or real clinical data.

    %env CUDA_VISIBLE_DEVICES=0
    %cd /kaggle/working
    !git clone -b stage-5.5.1/evaluation-integrity https://github.com/JyothirmayuduS/ResearchFlow.git
    %cd ResearchFlow/services/research-ai
    !pip install -q -r requirements.txt transformers peft accelerate bitsandbytes huggingface_hub ipywidgets

If the repo already exists, git pull --ff-only on the draft branch instead
of recloning. Use the notebook's HF_TOKEN secret if the adapter is private:

    import os
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")

Then:

    from training.model_lab import launch_lab
    close_lab = launch_lab()

Type a question into the displayed private widget. The callback invokes
the actual FastAPI Idea Analyst chat route, including evidence retrieval,
prompt construction, custom-only adapter generation and deterministic
verification. The response box is copyable. It rejects unexpected model
metadata rather than silently falling back. No public tunnel, no external
LLM provider, no production database. Retrieval can still access public
academic sources. Close using `close_lab()` or end the GPU notebook.
This optional notebook frontend is not the existing deployed website.

The server pins the base and adapter revisions for each run, checks the
exact adapter SHA-256 against HF LFS metadata or a supplied trusted
RESEARCHFLOW_ADAPTER_SHA256, only fetches adapter files (never the backup
archive), disables remote code and training, and serves the fixed alias.
The original base revision at training time is unknown; resolving the
current base does not establish that identity. Set
RESEARCHFLOW_BASE_REVISION and RESEARCHFLOW_ADAPTER_REVISION explicitly
after verification. It accepts one request at a time, limits prompt and
generation context, requires bearer authentication, and fails on invalid
JSON. 4-bit T4 inference and notebook widgets are not GPU-tested here.

## Existing website integration: separate validation environment

Deploy nothing until validation is approved. An internet-reachable HTTPS
GPU endpoint or colocated private GPU host must first serve the compatible
`/v1/models`, `/v1/chat/completions` and authenticated `/v1/identity`
interfaces. The included reference host binds only 127.0.0.1; never
expose the raw development server or a notebook public tunnel as a
production service. A properly authenticated reverse proxy and traffic
limits are required for a remote service.

On **staging research-ai only**, configure server-side:

    RESEARCHFLOW_MODEL_MODE=custom
    RESEARCHFLOW_MODEL_ID=researchflow-qwen25-7b-sft-v0-1
    RESEARCHFLOW_MODEL_BASE_URL=https://VALIDATED-GPU-ENDPOINT/v1
    RESEARCHFLOW_MODEL_API_KEY=SERVER_SIDE_SECRET
    RESEARCH_AI_SERVICE_TOKEN=SEPARATE_STAGING_SECRET

For an isolated Next.js preview, set its server-only
RESEARCH_AI_URL to that staging backend and RESEARCH_AI_SERVICE_TOKEN to
the matching staging token; do not use NEXT_PUBLIC_ for either secret.
Keep user auth and production data isolated; explicitly confirm the
browser response metadata is provider=researchflow and model is the
precise checkpoint alias. No production Render/Vercel changes have
been made. Do not repoint the production website at a Kaggle session or
the HF repository URL. A dedicated persistent GPU endpoint may cost
money; no paid resource should be created without owner approval.

Custom-only mode overrides legacy provider keys, planner/independent
model routing and fixture flags. Deterministic planning, retrieval and
verification remain enabled. An alias check alone is not a cryptographic
model attestation; verify server identity, artifact hash and revisions.
A successful offline protocol test tests wiring, not model quality,
GPU compatibility, actual model availability or hosted UI integration.
The existing 14-case smoke test is not an adequate promotion gate.

### Single GPU busy-state recovery

The owned-model pipeline no longer launches the short 18-second LLM
literature rerank or 35-second generative repair on the same GPU. The
deterministic retrieval, ranking, verifier and sanitization remain active.
A transport timeout can leave generation running, so the owned provider
does not automatically retry timeouts or capacity errors. The authenticated
`/v1/status` endpoint reports the inference lock; the notebook checks it
before sending another request. This does not cancel an active generation
or guarantee a response deadline. The local lab defaults to a 180-second
provider timeout and a 360-second request deadline, not production values.
The widget retains the request ID and failure category on failure.

Only launch once per kernel: duplicate attempts (even after a failed
load) are rejected before allocating weights. Closing does not guarantee
that Python releases all CUDA references; restart the kernel to relaunch.
These safeguards require actual T4 validation with the real adapter.

The notebook reserves a unique OS-assigned port on 127.0.0.1 before
loading weights and hands the reserved socket directly to Uvicorn.
It no longer depends on port 8001 being free. No public listener is
created. A local HTTP regression test uses a fixture generator (not
the actual GPU) to validate this startup path.
