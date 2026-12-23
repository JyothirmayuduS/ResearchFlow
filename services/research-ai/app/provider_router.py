"""Capability-aware free-provider router with circuit breakers and latency tracking.

Preserves the existing free-provider architecture (groq, gemini, openrouter,
huggingface, plus optional openai/anthropic) without assuming any specific
model ID remains permanently available.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Literal

ModelTier = Literal["fast", "balanced", "strong"]

# Cooldown windows (seconds) tuned for free-tier production reliability.
COOLDOWN_MODEL_UNAVAILABLE_SEC = float(
    os.getenv("ROUTER_COOLDOWN_MODEL_UNAVAILABLE_SEC", "1800") or "1800"
)
COOLDOWN_AUTH_QUOTA_SEC = float(
    os.getenv("ROUTER_COOLDOWN_AUTH_QUOTA_SEC", "900") or "900"
)
COOLDOWN_RATE_LIMIT_SEC = float(
    os.getenv("ROUTER_COOLDOWN_RATE_LIMIT_SEC", "60") or "60"
)
COOLDOWN_TRANSIENT_SEC = float(
    os.getenv("ROUTER_COOLDOWN_TRANSIENT_SEC", "120") or "120"
)
COOLDOWN_INVALID_SEC = float(
    os.getenv("ROUTER_COOLDOWN_INVALID_SEC", "90") or "90"
)
TRANSIENT_FAILURE_THRESHOLD = int(
    os.getenv("ROUTER_TRANSIENT_FAILURE_THRESHOLD", "2") or "2"
)
LATENCY_EMA_ALPHA = 0.35

# Capability preferences by tier (free-first; paid only if explicitly configured).
# These are routing priors, NOT availability guarantees — measured health and
# circuit-breaker state override static ordering at runtime.
TIER_PROVIDER_ORDER: dict[ModelTier, tuple[str, ...]] = {
    "fast": ("groq", "gemini", "openrouter", "openai", "anthropic", "huggingface"),
    "balanced": ("gemini", "groq", "openrouter", "openai", "anthropic", "huggingface"),
    "strong": ("anthropic", "openai", "gemini", "groq", "openrouter", "huggingface"),
}

# Expected baseline latency (ms) prior before any real measurement exists.
_DEFAULT_LATENCY_PRIOR_MS: dict[str, float] = {
    "groq": 1800.0,
    "gemini": 3200.0,
    "openrouter": 5500.0,
    "openai": 3000.0,
    "anthropic": 3500.0,
    "huggingface": 7000.0,
}

# Capability prior (0..1) used only as a tie-break alongside health & latency.
_DEFAULT_CAPABILITY_PRIOR: dict[str, float] = {
    "anthropic": 0.96,
    "openai": 0.92,
    "gemini": 0.86,
    "groq": 0.80,
    "openrouter": 0.78,
    "huggingface": 0.68,
}


@dataclass
class EndpointStats:
    provider: str
    model: str
    successes: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    last_failure_category: str = ""
    last_failure_at: float = 0.0
    last_success_at: float = 0.0
    open_until: float = 0.0
    latency_ema_ms: float = 0.0
    failure_counts: dict[str, int] = field(default_factory=dict)

    def is_open(self, now: float) -> bool:
        return self.open_until > now

    def success_rate(self) -> float:
        total = self.successes + self.failures
        if total == 0:
            return 0.85  # neutral prior so new models get a fair trial
        # Bayesian smoothing toward 0.8 to prevent 1/1 from dominating 20/21.
        return (self.successes + 1.6) / (total + 2.0)


class ProviderRouter:
    """Thread-safe health tracker and capability-aware selector for LLM endpoints."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._lock = threading.Lock()
        self._clock = clock or time.monotonic
        self._models: dict[tuple[str, str], EndpointStats] = {}
        self._providers: dict[str, EndpointStats] = {}

    def _model_stats(self, provider: str, model: str) -> EndpointStats:
        key = (provider, model)
        stats = self._models.get(key)
        if stats is None:
            stats = EndpointStats(provider=provider, model=model)
            self._models[key] = stats
        return stats

    def _provider_stats(self, provider: str) -> EndpointStats:
        stats = self._providers.get(provider)
        if stats is None:
            stats = EndpointStats(provider=provider, model="*")
            self._providers[provider] = stats
        return stats

    def record_success(self, provider: str, model: str, latency_ms: float = 0.0) -> None:
        now = self._clock()
        with self._lock:
            ms = self._model_stats(provider, model)
            ms.successes += 1
            ms.consecutive_failures = 0
            ms.last_success_at = now
            ms.open_until = 0.0
            if latency_ms > 0:
                if ms.latency_ema_ms <= 0:
                    ms.latency_ema_ms = latency_ms
                else:
                    ms.latency_ema_ms = (
                        LATENCY_EMA_ALPHA * latency_ms
                        + (1.0 - LATENCY_EMA_ALPHA) * ms.latency_ema_ms
                    )
            ps = self._provider_stats(provider)
            ps.successes += 1
            ps.consecutive_failures = 0
            ps.last_success_at = now
            ps.open_until = 0.0

    def record_failure(self, provider: str, model: str, category: str) -> None:
        now = self._clock()
        cat = (category or "unknown").strip().lower()
        if cat == "client_cancelled":
            # Caller disconnect is never the provider's fault.
            return
        with self._lock:
            ms = self._model_stats(provider, model)
            ms.failures += 1
            ms.consecutive_failures += 1
            ms.last_failure_category = cat
            ms.last_failure_at = now
            ms.failure_counts[cat] = ms.failure_counts.get(cat, 0) + 1

            ps = self._provider_stats(provider)
            ps.last_failure_category = cat
            ps.last_failure_at = now

            if cat in ("auth", "quota", "not_configured"):
                # Provider-key failure: open the whole provider immediately.
                ps.failures += 1
                ps.consecutive_failures += 1
                ps.open_until = max(ps.open_until, now + COOLDOWN_AUTH_QUOTA_SEC)
                ms.open_until = max(ms.open_until, now + COOLDOWN_AUTH_QUOTA_SEC)
            elif cat == "model_unavailable":
                # Dead/retired/404 model ID: isolate only that model for a long window
                # so fallback models on the same provider stay usable.
                ms.open_until = max(ms.open_until, now + COOLDOWN_MODEL_UNAVAILABLE_SEC)
            elif cat == "rate_limit":
                ms.open_until = max(ms.open_until, now + COOLDOWN_RATE_LIMIT_SEC)
            elif cat == "invalid_response":
                if ms.consecutive_failures >= TRANSIENT_FAILURE_THRESHOLD:
                    ms.open_until = max(ms.open_until, now + COOLDOWN_INVALID_SEC)
            elif cat in ("timeout", "unavailable"):
                if ms.consecutive_failures >= TRANSIENT_FAILURE_THRESHOLD:
                    backoff = min(
                        COOLDOWN_TRANSIENT_SEC * (2 ** (ms.consecutive_failures - TRANSIENT_FAILURE_THRESHOLD)),
                        900.0,
                    )
                    ms.open_until = max(ms.open_until, now + backoff)

    def is_model_available(self, provider: str, model: str) -> bool:
        now = self._clock()
        with self._lock:
            ps = self._providers.get(provider)
            if ps is not None and ps.is_open(now):
                return False
            ms = self._models.get((provider, model))
            if ms is not None and ms.is_open(now):
                return False
            return True

    def is_provider_available(self, provider: str) -> bool:
        now = self._clock()
        with self._lock:
            ps = self._providers.get(provider)
            return not (ps is not None and ps.is_open(now))

    def filter_healthy_models(self, provider: str, models: list[str]) -> list[str]:
        """Keep healthy models in order. If all are cooled down, return the least-recently-failed."""
        now = self._clock()
        with self._lock:
            ps = self._providers.get(provider)
            if ps is not None and ps.is_open(now):
                return []
            healthy = [
                m
                for m in models
                if not ((s := self._models.get((provider, m))) and s.is_open(now))
            ]
            if healthy:
                return healthy
            # Do not silently resurrect models explicitly marked 404/unavailable
            # while still inside cooldown.
            non_dead = [
                m
                for m in models
                if not (
                    (s := self._models.get((provider, m)))
                    and s.last_failure_category == "model_unavailable"
                    and s.is_open(now)
                )
            ]
            if non_dead:
                non_dead.sort(
                    key=lambda m: (
                        self._models[(provider, m)].open_until
                        if (provider, m) in self._models
                        else 0.0
                    )
                )
                return non_dead[:1]
            return []

    def score_provider(self, provider: str, models: list[str], tier: ModelTier) -> float:
        now = self._clock()
        with self._lock:
            ps = self._providers.get(provider)
            if ps is not None and ps.is_open(now):
                return -100.0
            usable = [
                m
                for m in models
                if not ((s := self._models.get((provider, m))) and s.is_open(now))
            ]
            if not usable:
                return -50.0
            best = usable[0]
            ms = self._models.get((provider, best))
            rel = ms.success_rate() if ms else 0.85
            lat = (
                ms.latency_ema_ms
                if ms and ms.latency_ema_ms > 0
                else _DEFAULT_LATENCY_PRIOR_MS.get(provider, 4000.0)
            )
            # Normalize latency score (0..1; faster = higher).
            lat_score = max(0.0, min(1.0, 1.0 - (lat - 800.0) / 14000.0))
            cap_score = _DEFAULT_CAPABILITY_PRIOR.get(provider, 0.70)
            order = TIER_PROVIDER_ORDER.get(tier, TIER_PROVIDER_ORDER["balanced"])
            try:
                rank_bonus = max(0.0, (len(order) - order.index(provider)) / len(order))
            except ValueError:
                rank_bonus = 0.0

            if tier == "fast":
                return 0.45 * lat_score + 0.30 * rel + 0.15 * rank_bonus + 0.10 * cap_score
            if tier == "strong":
                return 0.40 * cap_score + 0.30 * rel + 0.15 * rank_bonus + 0.15 * lat_score
            # balanced
            return 0.35 * rel + 0.30 * cap_score + 0.20 * lat_score + 0.15 * rank_bonus

    def rank_providers(
        self,
        candidates: list[str],
        models_lookup: Callable[[str], list[str]],
        tier: ModelTier = "balanced",
        *,
        exclude: set[str] | None = None,
    ) -> list[str]:
        ban = exclude or set()
        scored: list[tuple[float, int, str]] = []
        for idx, provider in enumerate(candidates):
            if provider in ban:
                continue
            models = models_lookup(provider)
            if not models:
                continue
            score = self.score_provider(provider, models, tier)
            if score <= -40.0:
                continue
            scored.append((score, -idx, provider))
        scored.sort(reverse=True)
        if scored:
            return [p for _, _, p in scored]
        # Half-open recovery fallback: if every provider is cooled down except
        # auth/quota failures, pick the earliest-expiring transient cooldown.
        now = self._clock()
        recover: list[tuple[float, str]] = []
        with self._lock:
            for provider in candidates:
                if provider in ban:
                    continue
                ps = self._providers.get(provider)
                if ps is not None and ps.is_open(now) and ps.last_failure_category in (
                    "auth",
                    "quota",
                    "not_configured",
                ):
                    continue
                models = models_lookup(provider)
                if not models:
                    continue
                valid_times = [
                    (
                        self._models[(provider, m)].open_until
                        if (provider, m) in self._models
                        else 0.0
                    )
                    for m in models
                    if not (
                        (s := self._models.get((provider, m)))
                        and s.last_failure_category == "model_unavailable"
                        and s.is_open(now)
                    )
                ]
                if not valid_times:
                    continue
                earliest = min(valid_times)
                recover.append((earliest, provider))
        recover.sort()
        return [p for _, p in recover[:1]]

    def health_snapshot(self) -> dict[str, object]:
        now = self._clock()
        with self._lock:
            open_models = [
                f"{p}:{m}"
                for (p, m), s in self._models.items()
                if s.is_open(now)
            ]
            open_providers = [
                p for p, s in self._providers.items() if s.is_open(now)
            ]
            total_ok = sum(s.successes for s in self._models.values())
            total_fail = sum(s.failures for s in self._models.values())
            return {
                "open_circuit_count": len(open_models),
                "open_providers": sorted(open_providers),
                "tracked_endpoints": len(self._models),
                "total_successes": total_ok,
                "total_failures": total_fail,
            }

    def reset(self) -> None:
        with self._lock:
            self._models.clear()
            self._providers.clear()


# Process-wide router instance (safe for multi-threaded FastAPI workers).
_GLOBAL_ROUTER = ProviderRouter()


def get_router() -> ProviderRouter:
    return _GLOBAL_ROUTER
