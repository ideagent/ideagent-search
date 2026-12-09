from __future__ import annotations

from typing import Protocol
from urllib.parse import urlparse

from ..models import SearchHit


class ProviderError(RuntimeError):
    """The backend could not serve the query (as opposed to 'no results')."""


FRESHNESS_VALUES = ("day", "week", "month", "year")


def check_freshness(freshness: str | None) -> None:
    if freshness is not None and freshness not in FRESHNESS_VALUES:
        raise ValueError(
            f"freshness must be one of {FRESHNESS_VALUES} or None, got {freshness!r}"
        )


class SearchProvider(Protocol):
    #: True when hits already carry query-relevant passages in `snippet`
    #: (e.g. Tavily), so the pipeline can skip fetching pages.
    returns_passages: bool

    # `freshness` (one of FRESHNESS_VALUES) is only passed when the caller sets it, so a
    # custom provider that cannot filter by date may omit the parameter.
    async def search(
        self, query: str, max_results: int = 8, *, freshness: str | None = None
    ) -> list[SearchHit]: ...


async def aclose_providers(*providers: object) -> None:
    """Closes every provider that holds resources (an HTTP client) and offers `aclose`."""
    for provider in providers:
        close = getattr(provider, "aclose", None)
        if close is not None:
            await close()


def is_web_url(url: str) -> bool:
    """Some engines (brave, yahoo, yandex) emit redirect stubs like '/go/v1/...' with no host: not fetchable."""
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def dedupe(hits: list[SearchHit]) -> list[SearchHit]:
    seen: set[str] = set()
    out: list[SearchHit] = []
    for h in hits:
        key = h.url.split("#")[0].rstrip("/")
        if key and key not in seen:
            seen.add(key)
            out.append(h)
    return out
