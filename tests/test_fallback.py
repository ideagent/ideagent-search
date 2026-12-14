import httpx
import pytest

from ideagent_search import (
    AgentWebSearch,
    CompositeProvider,
    FallbackProvider,
    ProviderError,
    Reranker,
    SearchHit,
)


def hits(prefix: str, n: int) -> list[SearchHit]:
    return [
        SearchHit(f"{prefix} {i}", f"https://{prefix}.example/{i}", "snippet")
        for i in range(n)
    ]


class FakeProvider:
    returns_passages = False

    def __init__(self, result: list[SearchHit] | Exception):
        self.result = result
        self.calls: list[dict] = []

    async def search(self, query, max_results=8, *, freshness=None):
        self.calls.append({"max_results": max_results, "freshness": freshness})
        if isinstance(self.result, Exception):
            raise self.result
        return self.result[:max_results]


class NoFreshnessProvider:
    returns_passages = False

    async def search(self, query, max_results=8):
        return []


async def test_fallback_not_called_when_primary_has_enough():
    primary, fallback = FakeProvider(hits("a", 3)), FakeProvider(hits("b", 5))
    out = await FallbackProvider(primary, fallback).search("q")
    assert len(out) == 3
    assert fallback.calls == []


async def test_fallback_fills_when_primary_short_and_dedupes():
    shared = SearchHit("dup", "https://a.example/0/", "snippet")
    primary = FakeProvider(hits("a", 2))
    fallback = FakeProvider([shared, *hits("b", 3)])
    out = await FallbackProvider(primary, fallback).search("q", 8)
    urls = [h.url for h in out]
    assert urls[:2] == ["https://a.example/0", "https://a.example/1"]
    assert len(urls) == 5  # the duplicate of a.example/0 is dropped


async def test_fallback_used_when_primary_raises():
    primary = FakeProvider(ProviderError("down"))
    fallback = FakeProvider(hits("b", 4))
    out = await FallbackProvider(primary, fallback).search("q")
    assert len(out) == 4


async def test_fallback_used_on_http_error():
    primary = FakeProvider(httpx.ConnectError("refused"))
    out = await FallbackProvider(primary, FakeProvider(hits("b", 3))).search("q")
    assert len(out) == 3


async def test_keeps_primary_hits_when_fallback_fails():
    primary = FakeProvider(hits("a", 2))
    fallback = FakeProvider(RuntimeError("throttled"))
    out = await FallbackProvider(primary, fallback).search("q")
    assert len(out) == 2


async def test_raises_when_both_fail():
    provider = FallbackProvider(
        FakeProvider(ProviderError("down")), FakeProvider(RuntimeError("throttled"))
    )
    with pytest.raises(ProviderError, match="throttled"):
        await provider.search("q")


async def test_freshness_forwarded_only_when_set():
    primary, fallback = FakeProvider([]), FakeProvider(hits("b", 3))
    provider = FallbackProvider(primary, fallback)
    await provider.search("q", freshness="year")
    assert primary.calls[0]["freshness"] == fallback.calls[0]["freshness"] == "year"
    # a provider without a `freshness` parameter must still work when none is requested
    await FallbackProvider(NoFreshnessProvider(), NoFreshnessProvider()).search("q")


async def test_max_results_respected():
    out = await FallbackProvider(FakeProvider(hits("a", 8)), FakeProvider([])).search(
        "q", 4
    )
    assert len(out) == 4


async def test_min_hits_is_configurable():
    primary, fallback = FakeProvider(hits("a", 2)), FakeProvider(hits("b", 1))
    await FallbackProvider(primary, fallback, min_hits=2).search("q")
    assert fallback.calls == []


class StubEmbedder:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class StubScorer:
    def score(self, query, texts):
        return [0.0 for _ in texts]


def test_default_factory_uses_composite_by_default():
    reranker = Reranker(StubScorer())
    ws = AgentWebSearch.default(
        "http://searx:8080", embedder=StubEmbedder(), reranker=reranker
    )
    assert ws.reranker is reranker
    assert isinstance(ws.provider, CompositeProvider)
    assert ws.ranker.min_floor == 0.70
    assert ws.min_relative == 0.85
    assert ws.recency_penalty == 0.3
    assert ws.auto_freshness is True


def test_default_factory_can_use_fallback_backend_and_embedding_floor():
    ws = AgentWebSearch.default(
        "http://searx:8080",
        embedder=StubEmbedder(),
        reranker=Reranker(StubScorer()),
        backend="fallback",
    )
    assert isinstance(ws.provider, FallbackProvider)
    assert ws.provider.primary.base_url == "http://searx:8080"
    assert ws.provider.min_hits == 3
    assert ws.ranker.min_floor == 0.70
    assert ws.min_relative == 0.85
    assert ws.recency_penalty == 0.3
    assert ws.auto_freshness is True
