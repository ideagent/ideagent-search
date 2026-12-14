from __future__ import annotations

import logging

import httpx

from ..models import SearchHit
from .base import ProviderError, check_freshness, dedupe, is_web_url

logger = logging.getLogger(__name__)


class SearXNGProvider:
    """Self-hosted SearXNG. Enable `json` under `search.formats` in settings.yml."""

    returns_passages = False

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        *,
        client: httpx.AsyncClient | None = None,
        categories: str = "general",
        language: str = "auto",
        timeout: float = 10.0,
    ):
        self.base_url = base_url.rstrip("/")
        self._own_client = client is None
        self.client = client or httpx.AsyncClient(timeout=timeout)
        self.categories, self.language = categories, language

    async def aclose(self) -> None:
        """Closes the HTTP client unless the caller supplied it."""
        if self._own_client:
            await self.client.aclose()

    async def search(
        self, query: str, max_results: int = 8, *, freshness: str | None = None
    ) -> list[SearchHit]:
        check_freshness(freshness)
        params = {
            "q": query,
            "format": "json",
            "categories": self.categories,
            "language": self.language,
        }
        if freshness:
            params["time_range"] = freshness  # SearXNG accepts day/week/month/year
        r = await self.client.get(f"{self.base_url}/search", params=params)
        r.raise_for_status()
        data = r.json()
        hits = [
            SearchHit(
                title=x.get("title", ""),
                url=x.get("url", ""),
                snippet=x.get("content", "") or "",
                score=x.get("score"),
                published=x.get("publishedDate"),
                source="searxng",
            )
            for x in data.get("results", [])
            if is_web_url(x.get("url", ""))
        ]
        hits = dedupe(hits)[:max_results]
        unresponsive = data.get("unresponsive_engines")
        if unresponsive:
            failed_str = ", ".join(
                f"{name} ({reason})" for name, reason in unresponsive
            )
            if not hits:
                raise ProviderError(
                    f"SearXNG returned no results; unresponsive engines: {failed_str}"
                )
            logger.warning("SearXNG reported unresponsive engines: %s", failed_str)

        logger.debug(
            "SearXNG: %d raw results -> %d deduplicated hits",
            len(data.get("results", [])),
            len(hits),
        )
        return hits
