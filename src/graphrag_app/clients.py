"""Factories for the Neo4j driver, the Gemini LLM and the Gemini embedder."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import certifi
import neo4j
from neo4j_graphrag.embeddings import GeminiEmbedder
from neo4j_graphrag.exceptions import LLMGenerationError
from neo4j_graphrag.llm import GeminiLLM
from neo4j_graphrag.utils.rate_limit import RetryRateLimitHandler

from .config import Settings


class RequestPacer:
    """Spaces requests evenly so we stay under a requests-per-minute quota.

    Each caller reserves the next free time slot and waits until it arrives.
    Works for threads and asyncio tasks alike, because only the slot
    bookkeeping happens under the lock; the waiting happens outside it.
    """

    def __init__(self, requests_per_minute: float) -> None:
        self._interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._next_slot = 0.0
        self._lock = threading.Lock()

    def reserve(self) -> float:
        """Return how many seconds the caller must wait for its slot."""
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_slot)
            self._next_slot = start + self._interval
            return start - now


# Waits (seconds) before retrying when Gemini is briefly overloaded.
OVERLOAD_RETRY_DELAYS = (3, 8, 20)


def _is_overloaded(exc: Exception) -> bool:
    return "503 UNAVAILABLE" in str(exc)


class PacedGeminiLLM(GeminiLLM):
    """GeminiLLM that respects a requests-per-minute budget.

    The KG builder fires extraction requests for several chunks concurrently,
    which quickly trips the Gemini free-tier limit. Pacing the calls (plus the
    retry handler for any 429 that still slips through) keeps ingestion going.
    That handler ignores 503 "high demand" errors, so those are retried here.
    """

    def __init__(self, *args: Any, requests_per_minute: float = 8, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pacer = RequestPacer(requests_per_minute)

    def invoke(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        for delay in (*OVERLOAD_RETRY_DELAYS, None):
            time.sleep(self._pacer.reserve())
            try:
                return super().invoke(*args, **kwargs)
            except LLMGenerationError as exc:
                if delay is None or not _is_overloaded(exc):
                    raise
                time.sleep(delay)

    async def ainvoke(self, *args: Any, **kwargs: Any):  # type: ignore[override]
        for delay in (*OVERLOAD_RETRY_DELAYS, None):
            await asyncio.sleep(self._pacer.reserve())
            try:
                return await super().ainvoke(*args, **kwargs)
            except LLMGenerationError as exc:
                if delay is None or not _is_overloaded(exc):
                    raise
                await asyncio.sleep(delay)


def _retry_handler() -> RetryRateLimitHandler:
    # Free-tier quotas reset per minute, so allow long waits between retries.
    return RetryRateLimitHandler(max_attempts=6, min_wait=5, max_wait=90)


def create_driver(settings: Settings) -> neo4j.Driver:
    """Neo4j driver that verifies TLS against certifi's CA bundle.

    With a `+s` URI the driver trusts only the operating system's certificate
    store. On Windows, that store often lacks newer roots such as the
    "SSL.com TLS RSA Root CA 2022" used by Neo4j Aura (Windows downloads such
    roots on demand for its own apps, not for Python). The connection then
    fails with "Unable to retrieve routing information" (cause:
    CERTIFICATE_VERIFY_FAILED). So for `+s` URIs we keep encryption and full
    verification, but verify against certifi's up-to-date Mozilla CA bundle.
    """
    auth = (settings.neo4j_username, settings.neo4j_password)
    scheme, sep, rest = settings.neo4j_uri.partition("://")
    if sep and scheme in ("neo4j+s", "bolt+s"):
        return neo4j.GraphDatabase.driver(
            f"{scheme.removesuffix('+s')}://{rest}",
            auth=auth,
            encrypted=True,
            trusted_certificates=neo4j.TrustCustomCAs(certifi.where()),
        )
    # neo4j:// / bolt:// (local, unencrypted) and +ssc URIs: use as given.
    return neo4j.GraphDatabase.driver(settings.neo4j_uri, auth=auth)


def create_llm(settings: Settings, *, json_output: bool = False) -> PacedGeminiLLM:
    """Gemini chat model.

    json_output=True asks Gemini for a JSON response, which the entity/relation
    extractor needs. Answers and Cypher generation use plain text.
    """
    model_params: dict[str, Any] = {"temperature": 0.0}
    if json_output:
        model_params["response_mime_type"] = "application/json"
    return PacedGeminiLLM(
        model_name=settings.llm_model,
        model_params=model_params,
        requests_per_minute=settings.llm_requests_per_minute,
        rate_limit_handler=_retry_handler(),
        api_key=settings.google_api_key,
    )


def create_embedder(settings: Settings) -> GeminiEmbedder:
    return GeminiEmbedder(
        model=settings.embedding_model,
        embedding_dim=settings.embedding_dimensions,
        rate_limit_handler=_retry_handler(),
        api_key=settings.google_api_key,
    )
