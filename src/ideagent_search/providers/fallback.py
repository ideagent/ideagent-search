from __future__ import annotations

import logging

import httpx

from ..models import SearchHit
from .base import ProviderError, SearchProvider, aclose_providers, dedupe

logger = logging.getLogger(__name__)

MIN_HITS = 3


class FallbackProvider:
    """Queries `primary`; asks `fallback` only when the primary falls short.

    The fallback runs when the primary raises or returns fewer than `min_hits` results. This
    keeps rate-limited engines (DDGS) out of the normal path. Fallback hits are appended after
    the primary's and deduplicated by URL.
    """

    def __init__(
        self,
        primary: SearchProvider,
        fallback: SearchProvider,
        min_hits: int = MIN_HITS,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.min_hits = min_hits
        self.returns_passages = all(
            getattr(p, "returns_passages", False) for p in (primary, fallback)
        )

    async def aclose(self) -> None:
        await aclose_providers(self.primary, self.fallback)

    @staticmethod
    async def _query(
        provider: SearchProvider, query: str, max_results: int, freshness: str | None
    ) -> list[SearchHit]:
        # `freshness` is only passed when set: a custom provider may not accept it.
        kw = {"freshness": freshness} if freshness else {}
        return await provider.search(query, max_results, **kw)

    async def search(
        self, query: str, max_results: int = 8, *, freshness: str | None = None
    ) -> list[SearchHit]:
        primary_error: Exception | None = None
        hits: list[SearchHit] = []
        try:
            hits = await self._query(self.primary, query, max_results, freshness)
        except (ProviderError, httpx.HTTPError) as exc:
            primary_error = exc
            logger.warning("primary provider failed: %s: %s", type(exc).__name__, exc)

        if len(hits) >= self.min_hits:
            return hits[:max_results]

        logger.info(
            "primary returned %d hit(s) (< %d), querying fallback",
            len(hits),
            self.min_hits,
        )
        try:
            extra = await self._query(self.fallback, query, max_results, freshness)
        except Exception as exc:
            if hits:
                logger.warning(
                    "fallback provider failed, keeping primary hits: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                return hits
            raise ProviderError(
                f"primary and fallback providers failed (primary: {primary_error!r}; "
                f"fallback: {type(exc).__name__}: {exc})"
            ) from exc
        return dedupe(hits + extra)[:max_results]
