from __future__ import annotations

import httpx

from ..models import SearchHit
from .base import check_freshness


class TavilyProvider:
    """Optional BYOK provider. Cost: 1 credit per `basic` search, 2 for `advanced`.

    Settings are pinned to the cheapest, smallest-response combination:
    basic depth, no LLM answer, no raw page content.
    """

    returns_passages = True
    URL = "https://api.tavily.com/search"

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.AsyncClient | None = None,
        chunks_per_source: int = 2,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        timeout: float = 15.0,
    ):
        self.api_key = api_key
        self._own_client = client is None
        self.client = client or httpx.AsyncClient(timeout=timeout)
        self.chunks_per_source = chunks_per_source
        self.include_domains = include_domains
        self.exclude_domains = exclude_domains

    async def aclose(self) -> None:
        """Closes the HTTP client unless the caller supplied it."""
        if self._own_client:
            await self.client.aclose()

    async def search(
        self, query: str, max_results: int = 5, *, freshness: str | None = None
    ) -> list[SearchHit]:
        check_freshness(freshness)
        body: dict = {
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "chunks_per_source": self.chunks_per_source,
            "include_answer": False,
            "include_raw_content": False,
        }
        if freshness:
            body["time_range"] = freshness  # Tavily accepts day/week/month/year
        if self.include_domains:
            body["include_domains"] = self.include_domains
        if self.exclude_domains:
            body["exclude_domains"] = self.exclude_domains
        r = await self.client.post(
            self.URL, json=body, headers={"Authorization": f"Bearer {self.api_key}"}
        )
        r.raise_for_status()
        return [
            SearchHit(
                title=x.get("title", ""),
                url=x.get("url", ""),
                snippet=x.get("content", "") or "",
                score=x.get("score"),
                published=x.get("published_date"),
                source="tavily",
            )
            for x in r.json().get("results", [])
        ]
