import pytest

from ideagent_search import (
    AgentWebSearch,
    CompositeProvider,
    EmbeddingRanker,
    ProviderError,
    SearchHit,
    WebSearch,
    extract_page,
)


class DummyEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        # Returns simple orthogonal/aligned vectors for testing
        out = []
        for t in texts:
            if "target" in t:
                out.append([1.0, 0.0])
            elif "low" in t:
                out.append([0.2, 0.8])
            else:
                out.append([0.0, 1.0])
        return out


class MockProvider:
    def __init__(self, name: str, hits: list[SearchHit], fail: bool = False):
        self.name = name
        self.hits = hits
        self.fail = fail
        self.returns_passages = False

    async def search(
        self, query: str, max_results: int = 8, *, freshness: str | None = None
    ) -> list[SearchHit]:
        if self.fail:
            raise ProviderError(f"Provider {self.name} connection failed")
        return self.hits[:max_results]


@pytest.mark.asyncio
async def test_composite_provider_merges_and_deduplicates():
    p1 = MockProvider(
        "searxng",
        [
            SearchHit(
                "Page 1",
                "https://example.com/page1",
                "Snippet 1 searxng",
                published="2026-01-01",
                source="searxng",
            ),
            SearchHit(
                "Page 2", "https://example.com/page2", "Snippet 2", source="searxng"
            ),
        ],
    )
    p2 = MockProvider(
        "ddgs",
        [
            SearchHit(
                "Page 1 Alt",
                "https://example.com/page1/",
                "Longer snippet 1 ddgs",
                source="ddgs",
            ),
            SearchHit(
                "Page 3",
                "https://example.com/page3",
                "Snippet 3",
                published="2026-02-01",
                source="ddgs",
            ),
        ],
    )

    composite = CompositeProvider([p1, p2])
    hits = await composite.search("test query", max_results=5)

    assert len(hits) == 3
    # example.com/page1 was present in both, so its RRF score is highest
    top = hits[0]
    assert "example.com/page1" in top.url
    assert top.published == "2026-01-01"  # preserved from p1
    assert "Longer snippet 1 ddgs" in top.snippet  # longer snippet picked
    assert "searxng" in top.source and "ddgs" in top.source


@pytest.mark.asyncio
async def test_composite_provider_per_provider_cap():
    def hits(prefix: str) -> list[SearchHit]:
        return [
            SearchHit(f"{prefix} {i}", f"https://{prefix}.com/{i}", "s")
            for i in range(8)
        ]

    composite = CompositeProvider(
        [MockProvider("a", hits("a")), MockProvider("b", hits("b"))], per_provider=5
    )
    merged = await composite.search("test query", max_results=20)
    assert len(merged) == 10  # 5 from each provider, all distinct
    assert sum("a.com" in h.url for h in merged) == 5


@pytest.mark.asyncio
async def test_composite_provider_falls_back_when_one_fails():
    p1 = MockProvider("broken", [], fail=True)
    p2 = MockProvider(
        "ddgs",
        [
            SearchHit(
                "Page 1", "https://example.com/page1", "Snippet 1", source="ddgs"
            ),
        ],
    )

    composite = CompositeProvider([p1, p2])
    hits = await composite.search("test query")
    assert len(hits) == 1
    assert hits[0].url == "https://example.com/page1"


@pytest.mark.asyncio
async def test_composite_provider_raises_when_all_fail():
    p1 = MockProvider("broken1", [], fail=True)
    p2 = MockProvider("broken2", [], fail=True)

    composite = CompositeProvider([p1, p2])
    with pytest.raises(ProviderError):
        await composite.search("test query")


def test_extract_page_extracts_published_date():
    html = """<!DOCTYPE html>
    <html>
    <head>
        <title>Release Notes 2026</title>
        <meta name="date" content="2026-04-15" />
    </head>
    <body>
        <article>
            <p>This is a sufficiently long paragraph describing the release notes and features in version 2026.</p>
        </article>
    </body>
    </html>"""
    page = extract_page(html, "https://example.com/notes")
    assert page is not None
    assert page.published == "2026-04-15"
    assert "Release Notes 2026" in page.title


@pytest.mark.asyncio
async def test_pipeline_propagates_extracted_page_date_and_auto_freshness():
    calls = []

    class DateAwareProvider:
        returns_passages = False

        async def search(
            self, query: str, max_results: int = 8, *, freshness: str | None = None
        ):
            calls.append(freshness)
            return [
                SearchHit("Notes", "https://example.com/notes", "release notes snippet")
            ]

    async def fake_fetch(urls):
        html = """<html>
        <head><title>Notes</title><meta name="date" content="2026-03-01"/></head>
        <body><article><p>Release notes content with full features and fixes explained.</p></article></body>
        </html>"""
        return {u: html for u in urls}

    ws = WebSearch(DateAwareProvider(), fetch_many=fake_fetch, auto_freshness=True)
    resp = await ws.search("latest 2026 release notes")

    # auto_freshness should detect 'latest' & '2026' and pass freshness='year'
    assert calls == ["year"]
    assert resp.passages
    assert resp.passages[0].published == "2026-03-01"


def test_embedding_ranker_min_floor():
    ranker = EmbeddingRanker(DummyEmbedder(), min_floor=0.5)
    scores = ranker.rank("target", ["target text", "low match", "other"])
    assert scores[0] > 0.9
    assert scores[1] == 0.0  # below 0.5 floor -> zeroed out
    assert scores[2] == 0.0


@pytest.mark.asyncio
async def test_agent_websearch_defaults():
    class DummyProvider:
        returns_passages = False

        async def search(
            self, query: str, max_results: int = 8, *, freshness: str | None = None
        ):
            return [
                SearchHit(
                    "FastAPI",
                    "https://example.com/api",
                    "FastAPI websocket disconnect tutorial",
                )
            ]

    async def fake_fetch(urls):
        html = """<html><body><article>
        <p>Sentence one about irrelevant cookies and weather.</p>
        <p>FastAPI websocket disconnect tutorial and how to handle it properly.</p>
        <p>Sentence three about copyright footer details.</p>
        </article></body></html>"""
        return {u: html for u in urls}

    aws = AgentWebSearch(DummyProvider(), fetch_many=fake_fetch)
    assert aws.auto_freshness is True
    assert aws.trim_relative == 0.7
    assert aws.max_tokens == 500

    resp = await aws.search("FastAPI websocket disconnect")
    assert resp.passages
    # Verify trimming occurred (cookie / footer fluff dropped)
    assert any("disconnect" in p.text for p in resp.passages)
    assert not any("weather" in p.text for p in resp.passages)
