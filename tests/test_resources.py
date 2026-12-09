import logging

import httpx

from ideagent_search import (
    CompositeProvider,
    DDGSProvider,
    FallbackProvider,
    SearXNGProvider,
    TavilyProvider,
    WebSearch,
)


async def no_pages(urls):
    return {u: None for u in urls}


async def test_providers_close_the_client_they_created_but_not_a_supplied_one():
    own = SearXNGProvider("http://sx")
    await own.aclose()
    assert own.client.is_closed

    shared = httpx.AsyncClient()
    borrowed = TavilyProvider("tvly-x", client=shared)
    await borrowed.aclose()
    assert not shared.is_closed
    await shared.aclose()


async def test_web_search_close_reaches_nested_providers():
    searx, tavily = SearXNGProvider("http://sx"), TavilyProvider("tvly-x")
    composite = CompositeProvider([FallbackProvider(searx, DDGSProvider()), tavily])
    async with WebSearch(composite, fetch_many=no_pages):
        pass
    assert searx.client.is_closed and tavily.client.is_closed


async def test_ddgs_warns_when_it_returns_nothing_usable(monkeypatch, caplog):
    import ddgs

    class FakeDDGS:
        def text(self, query, max_results=8, timelimit=None):
            return [{"title": "Ad", "href": "/go/v1/abc", "body": "stub"}]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    with caplog.at_level(logging.WARNING, logger="ideagent_search.providers.ddgs"):
        assert await DDGSProvider(retries=0).search("q") == []
    assert "no usable hits" in caplog.text
