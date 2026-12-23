from __future__ import annotations

import hmac
import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .health import diagnostic_allowed, health_snapshot, run_provider_diagnostic
from .observability import (
    begin_request,
    current_request_id,
    fallback_attempts,
    failure_category,
    latency_ms,
    log_ai_event,
    new_request_id,
    set_failure_category,
)
from .provider import (
    PROMPT_VERSION,
    active_model,
    active_provider,
    ai_mode,
    any_live_key_configured,
    live_cascade_order,
    orchestration_strategy,
    reset_live_meta,
    response_meta,
    run_brief,
    run_chat,
    run_chat_compare,
    run_clarify,
    run_context,
    run_questions,
)
from .schemas import (
    BriefRequest,
    ChatRequest,
    ClarifyRequest,
    ContextRequest,
    QuestionsRequest,
)

app = FastAPI(
    title="ResearchFlow research-ai",
    version="0.8.0",
    description="Stage 2 Idea Analyst module — structured clarify/brief/questions endpoints.",
)

_origins = [
    o.strip()
    for o in os.getenv(
        "RESEARCH_AI_CORS_ORIGINS",
        "http://localhost:3000,https://researchflow-nine.vercel.app",
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
)


def configured_service_token() -> str:
    return os.getenv("RESEARCH_AI_SERVICE_TOKEN", "").strip()


def production_host() -> bool:
    """Render sets RENDER=true. RESEARCH_AI_ENV=production is the explicit override."""
    if os.getenv("RESEARCH_AI_ENV", "").strip().lower() == "production":
        return True
    return bool(os.getenv("RENDER", "").strip())


def verify_token(authorization: Annotated[str | None, Header()] = None) -> None:
    expected = configured_service_token()
    if not expected:
        set_failure_category("not_configured")
        raise HTTPException(
            status_code=503,
            detail="RESEARCH_AI_SERVICE_TOKEN is not configured",
        )
    provided = (authorization or "").strip()
    expected_header = f"Bearer {expected}"
    token_ok = (
        bool(provided)
        and len(provided) == len(expected_header)
        and hmac.compare_digest(provided, expected_header)
    )
    if not token_ok:
        set_failure_category("auth")
        raise HTTPException(status_code=401, detail="Unauthorized")
    if production_host() and ai_mode() == "fixture":
        set_failure_category("not_configured")
        raise HTTPException(
            status_code=503,
            detail="Production research-ai requires AI_MODE=live and at least one provider key",
        )


def _meta() -> dict[str, str]:
    meta = response_meta()
    meta["request_id"] = current_request_id()
    meta["latency_ms"] = str(latency_ms())
    meta["fallback_attempts"] = str(fallback_attempts())
    category = failure_category()
    if category:
        meta["failure_category"] = category
    return meta


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = new_request_id(request.headers.get("x-request-id"))
    begin_request(request_id)
    reset_live_meta()
    try:
        response = await call_next(request)
    except Exception:
        log_ai_event(
            request_type=request.url.path,
            success=False,
            failure_category_value=failure_category() or "unknown",
        )
        raise
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    if request.url.path.startswith("/v1/"):
        meta = response_meta()
        log_ai_event(
            request_type=request.url.path,
            success=False,
            provider=str(meta.get("provider") or ""),
            model=str(meta.get("model") or ""),
            failure_category_value=failure_category()
            or ("auth" if exc.status_code in (401, 403) else "unavailable"),
        )
    headers = {"X-Request-ID": current_request_id()}
    if exc.headers:
        headers.update({str(k): str(v) for k, v in exc.headers.items()})
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=headers,
    )


@app.get("/health")
def health() -> dict[str, object]:
    cascade = live_cascade_order()
    token_configured = bool(configured_service_token())
    snapshot = health_snapshot()
    # live_ready remains "keys configured", not proof a model can complete.
    return {
        "status": "ok",
        "module": "idea_analyst",
        "process": snapshot["process"],
        "ai_mode": snapshot["ai_mode"],
        "ai_mode_source": snapshot["ai_mode_source"],
        "provider": active_provider(),
        "model": active_model(),
        "cascade": ",".join(cascade) if cascade else "",
        "orchestration": orchestration_strategy()
        if ai_mode() == "live"
        else "fixture",
        "prompt_version": PROMPT_VERSION,
        "service_auth": "configured" if token_configured else "missing",
        "provider_keys": snapshot["provider_keys"],
        "provider_keys_configured": snapshot["provider_keys_configured"],
        "provider_availability": snapshot["provider_availability"],
        "live_ready": "yes" if any_live_key_configured() else "no",
    }


@app.get("/v1/diagnostics/providers")
def provider_diagnostics(_: None = Depends(verify_token)):
    allowed, retry_after = diagnostic_allowed()
    if not allowed:
        set_failure_category("rate_limit")
        raise HTTPException(
            status_code=429,
            detail="Provider diagnostic is rate limited",
            headers={"Retry-After": str(retry_after)},
        )
    return run_provider_diagnostic()


def _run_protected(request_type: str, runner):
    try:
        result = runner()
        payload = result.model_dump() if hasattr(result, "model_dump") else dict(result)
        meta = _meta()
        payload["_meta"] = meta
        log_ai_event(
            request_type=request_type,
            success=True,
            provider=str(meta.get("provider") or ""),
            model=str(meta.get("model") or ""),
        )
        return payload
    except HTTPException:
        raise
    except Exception:
        set_failure_category("unknown")
        raise


@app.post("/v1/idea/clarify")
def idea_clarify(
    req: ClarifyRequest,
    _: None = Depends(verify_token),
):
    return _run_protected("/v1/idea/clarify", lambda: run_clarify(req))


@app.post("/v1/idea/chat")
def idea_chat(
    req: ChatRequest,
    _: None = Depends(verify_token),
):
    return _run_protected("/v1/idea/chat", lambda: run_chat(req))


@app.post("/v1/idea/chat/compare")
def idea_chat_compare(
    req: ChatRequest,
    _: None = Depends(verify_token),
):
    """Same prompt on every configured model — for side-by-side quality checks."""
    return _run_protected("/v1/idea/chat/compare", lambda: run_chat_compare(req))


@app.post("/v1/idea/brief")
def idea_brief(
    req: BriefRequest,
    _: None = Depends(verify_token),
):
    return _run_protected("/v1/idea/brief", lambda: run_brief(req))


@app.post("/v1/idea/questions")
def idea_questions(
    req: QuestionsRequest,
    _: None = Depends(verify_token),
):
    return _run_protected("/v1/idea/questions", lambda: run_questions(req))


@app.post("/v1/idea/context")
def idea_context(
    req: ContextRequest,
    _: None = Depends(verify_token),
):
    """Extract or merge project research context without generating student-facing prose."""
    return _run_protected("/v1/idea/context", lambda: run_context(req))
