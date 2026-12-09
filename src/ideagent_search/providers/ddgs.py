from __future__ import annotations

import asyncio
import logging
from urllib.parse import urlparse

from ..models import SearchHit
from .base import check_freshness, dedupe, is_web_url

logger = logging.getLogger(__name__)

RETRY_DELAY_S = 1.5
NO_RESULTS_MARKER = "no results found"
AD_REDIRECT_PATHS = (
    "/aclick",
)  # Bing sponsored results, passed through by the ddgs "auto" backend


def is_organic_url(url: str) -> bool:
    """A fetchable web URL that is not a sponsored-result redirect."""
    return is_web_url(url) and not urlparse(url).path.startswith(AD_REDIRECT_PATHS)


class DDGSProvider:
    """Zero-setup fallback (pip install ideagent_search[ddgs]). Thinner results than SearXNG.

    DuckDuckGo signals "nothing found" by raising, and also does so when it
    throttles quietly. We retry once, then treat a persistent "no results" as an
    empty result list; rate-limit and timeout errors still propagate.
    """

    returns_passages = False

    def __init__(self, retries: int = 1):
        self.retries = retries

    async def search(
        self, query: str, max_results: int = 8, *, freshness: str | None = None
    ) -> list[SearchHit]:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

        check_freshness(freshness)
        timelimit = (
            freshness[0] if freshness else None
        )  # day/week/month/year -> d/w/m/y

        def run() -> list[dict]:
            return list(
                DDGS().text(query, max_results=max_results, timelimit=timelimit)
            )

        for attempt in range(self.retries + 1):
            last_attempt = attempt == self.retries
            try:
                rows = await asyncio.to_thread(run)
                # The "auto" backend sometimes picks an engine (yandex) that only returns unfetchable
                # redirect stubs; a retry usually lands on another engine.
                if (
                    not rows
                    or any(is_organic_url(x.get("href", "")) for x in rows)
                    or last_attempt
                ):
                    break
            except (RatelimitException, TimeoutException):
                if last_attempt:
                    raise
            except DDGSException as exc:
                if NO_RESULTS_MARKER not in str(exc).lower():
                    raise
                if last_attempt:
                    # DuckDuckGo also answers like this when it throttles without an error.
                    logger.warning(
                        "ddgs found no results for %r (or is throttling)", query
                    )
                    return []
            await asyncio.sleep(RETRY_DELAY_S)

        hits = dedupe(
            [
                SearchHit(
                    title=x.get("title", ""),
                    url=x.get("href", ""),
                    snippet=x.get("body", ""),
                    source="ddgs",
                )
                for x in rows
                if is_organic_url(x.get("href", ""))
            ]
        )
        if not hits:
            logger.warning(
                "ddgs returned no usable hits for %r (%d raw rows were ads or stubs)",
                query,
                len(rows),
            )
        return hits
