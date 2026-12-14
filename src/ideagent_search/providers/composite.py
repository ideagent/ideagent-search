from __future__ import annotations

import asyncio
from collections.abc import Sequence
import logging
from urllib.parse import urlparse

from ..models import SearchHit
from .base import ProviderError, SearchProvider, aclose_providers

logger = logging.getLogger(__name__)


def _norm_url(url: str) -> str:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/")
    query = parsed.query
    base = f"{scheme}://{netloc}{path}"
    return f"{base}?{query}" if query else base


class CompositeProvider:
    """Queries multiple search providers in parallel and fuses results via Reciprocal Rank Fusion (RRF).

    Combines the recall and engine coverage of SearXNG with the freshness and spam-filtering
    of DDGS, ensuring reliable search even if one provider is throttled or offline.
    """

    def __init__(
        self,
        providers: Sequence[SearchProvider],
        rrf_k: int = 60,
        timeout_per_provider: float = 6.0,
        per_provider: int | None = None,
    ) -> None:
        """`per_provider` caps the hits asked from each provider (None = use `max_results`)."""
        if not providers:
            raise ValueError("CompositeProvider requires at least one provider")
        self.providers = list(providers)
        self.rrf_k = rrf_k
        self.timeout_per_provider = timeout_per_provider
        self.per_provider = per_provider
        self.returns_passages = all(
            getattr(p, "returns_passages", False) for p in self.providers
        )

    async def aclose(self) -> None:
        await aclose_providers(*self.providers)

    async def _query_single(
        self,
        provider: SearchProvider,
        query: str,
        max_results: int,
        freshness: str | None,
    ) -> list[SearchHit]:
        kw = {}
        if (
            freshness
            and hasattr(provider.search, "__code__")
            and "freshness" in provider.search.__code__.co_varnames
        ):
            kw["freshness"] = freshness
        coro = provider.search(query, max_results=max_results, **kw)
        if self.timeout_per_provider > 0:
            return await asyncio.wait_for(coro, timeout=self.timeout_per_provider)
        return await coro

    async def search(
        self, query: str, max_results: int = 8, *, freshness: str | None = None
    ) -> list[SearchHit]:
        per_provider = self.per_provider or max_results
        tasks = [
            asyncio.create_task(self._query_single(p, query, per_provider, freshness))
            for p in self.providers
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successful_lists: list[list[SearchHit]] = []
        errors: list[BaseException] = []
        for p, r in zip(self.providers, results):
            p_name = type(p).__name__
            if isinstance(r, BaseException):
                logger.warning("CompositeProvider: %s failed: %s", p_name, r)
                errors.append(r)
            else:
                logger.debug("CompositeProvider: %s returned %d hits", p_name, len(r))
                successful_lists.append(r)

        if not successful_lists:
            msg = "; ".join(
                f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                for e in errors
            )
            raise ProviderError(f"All composite providers failed: {msg}")

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[str, float] = {}
        canonical_hits: dict[str, SearchHit] = {}

        for hit_list in successful_lists:
            for rank, hit in enumerate(hit_list):
                key = _norm_url(hit.url)
                rrf_scores[key] = rrf_scores.get(key, 0.0) + (
                    1.0 / (self.rrf_k + rank + 1)
                )
                if key not in canonical_hits:
                    canonical_hits[key] = SearchHit(
                        title=hit.title,
                        url=hit.url,
                        snippet=hit.snippet,
                        published=hit.published,
                        source=hit.source,
                    )
                else:
                    existing = canonical_hits[key]
                    if not existing.published and hit.published:
                        existing.published = hit.published
                    if len(hit.snippet) > len(existing.snippet):
                        existing.snippet = hit.snippet
                    if hit.source and hit.source not in existing.source:
                        existing.source = (
                            f"{existing.source},{hit.source}"
                            if existing.source
                            else hit.source
                        )

        sorted_keys = sorted(
            rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True
        )
        out: list[SearchHit] = []
        for k in sorted_keys[:max_results]:
            hit = canonical_hits[k]
            hit.score = rrf_scores[k]
            out.append(hit)
        logger.debug(
            "CompositeProvider: fused %d provider list(s) into %d unique hits (returning %d)",
            len(successful_lists),
            len(canonical_hits),
            len(out),
        )
        return out
