import hashlib
import json

import httpx
import pytest

from ideagent_search import (
    Fetcher,
    HybridRanker,
    LexicalRanker,
    Passage,
    ProviderError,
    SearchHit,
    SearXNGProvider,
    TavilyProvider,
    WebSearch,
    chunk_text,
    is_public_url,
    pack,
)
from ideagent_search.pipeline import _blend_with_engine_order
from ideagent_search.rank import _minmax

DOC = """<html><head><title>FastAPI WebSockets</title></head><body>
<nav>Home Pricing Login Contact</nav>
<article><h1>WebSockets</h1>
<p>To cancel a running task when the client disconnects, catch WebSocketDisconnect and call task.cancel().</p>
<p>Always await the cancelled task so the CancelledError is handled and resources are released properly.</p>
<p>Unrelated: our company was founded in 1999 and we love cookies and coffee and long walks on the beach.</p>
</article><footer>Copyright spam links</footer></body></html>"""


class FakeProvider:
    returns_passages = False

    async def search(self, query, max_results=8):
        return [
            SearchHit(
                "Cooking",
                "https://a.example/cook",
                "Best cookie recipes and baking tips",
            ),
            SearchHit(
                "FastAPI WebSockets",
                "https://b.example/ws",
                "Cancel a task on websocket disconnect",
            ),
        ]


class HashEmbedder:
    def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in t.lower().split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
            out.append(v)
        return out


def test_chunk_keeps_code_fence_whole():
    text = "Intro paragraph.\n\n```python\nx = 1\n\ny = 2\n```\n\nOutro paragraph."
    chunks = chunk_text(text, max_chars=200, min_chars=1)
    assert any("x = 1\n\ny = 2" in c for c in chunks)


def test_pack_respects_budget_dedupes_and_caps_per_url():
    ps = [
        Passage("alpha beta " * 20, "u1", "t", 0.9),
        Passage("alpha beta " * 20, "u2", "t", 0.8),
        Passage("gamma " * 20, "u1", "t", 0.7),
        Passage("delta " * 20, "u1", "t", 0.6),
    ]
    out = pack(ps, max_tokens=1000, max_per_url=2)
    assert len([p for p in out if p.url == "u1"]) == 2
    assert len(out) == 2  # u2 duplicate dropped, third u1 passage capped
    tiny = pack(ps, max_tokens=40)
    assert sum(p.tokens for p in tiny) <= 40


def test_lexical_ranker_prefers_matching_text():
    s = LexicalRanker().rank(
        "cancel websocket task", ["cookie recipes", "cancel the websocket task now"]
    )
    assert s[1] > s[0]


@pytest.mark.parametrize("ranker", [LexicalRanker(), HybridRanker(HashEmbedder())])
async def test_pipeline_returns_only_relevant_passages(ranker):
    async def fake_fetch(urls):
        return {u: (DOC if "b.example" in u else None) for u in urls}

    ws = WebSearch(
        FakeProvider(),
        ranker,
        fetch_many=fake_fetch,
        fetch_top=2,
        max_tokens=120,
        chunk_chars=130,
        passages_per_url=1,
    )
    r = await ws.search("cancel task on websocket disconnect")
    assert r.passages
    assert r.tokens <= 120
    top = r.passages[0]
    assert "cancel" in top.text.lower()
    assert "cookies" not in r.to_markdown()
    assert "Copyright spam" not in r.to_markdown()  # boilerplate stripped
    assert r.to_dict()["results"][0]["url"] == top.url


def test_hybrid_ranker_keeps_signal_when_scores_tie():
    ranker = HybridRanker(HashEmbedder())
    assert ranker.rank("cancel task", ["cancel task now"]) == [1.0]  # single candidate
    assert _minmax([2.0, 2.0]) == [1.0, 1.0]  # tied with signal
    assert _minmax([0.0, 0.0]) == [0.0, 0.0]  # tied without signal stays irrelevant


async def test_zero_max_tokens_is_respected_not_treated_as_unset():
    async def fail(urls):
        return {u: None for u in urls}

    ws = WebSearch(FakeProvider(), fetch_many=fail, max_tokens=1200)
    r = await ws.search("cancel task websocket", max_tokens=0)
    assert r.tokens == 0 and not r.passages


async def test_pipeline_falls_back_to_snippets_when_fetch_fails():
    async def fail(urls):
        return {u: None for u in urls}

    ws = WebSearch(FakeProvider(), fetch_many=fail)
    r = await ws.search("cancel task websocket")
    assert r.pages_fetched == 0 and r.passages
    assert r.passages[0].url == "https://b.example/ws"


async def test_searxng_parses_and_dedupes():
    def handler(req):
        assert req.url.params["format"] == "json"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "A",
                        "url": "https://x.io/a",
                        "content": "ca",
                        "score": 2.0,
                    },
                    {"title": "A dup", "url": "https://x.io/a/", "content": "dup"},
                    {"title": "B", "url": "https://x.io/b", "content": "cb"},
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hits = await SearXNGProvider("http://sx", client=client).search("q", 5)
    assert [h.url for h in hits] == ["https://x.io/a", "https://x.io/b"]


async def test_searxng_drops_hostless_redirect_stubs():
    def handler(req):
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "stub", "url": "http:///go/v1/abc", "content": "x"},
                    {"title": "ftp", "url": "ftp://x.io/f", "content": "x"},
                    {"title": "ok", "url": "https://x.io/a", "content": "ca"},
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    hits = await SearXNGProvider("http://sx", client=client).search("q", 5)
    assert [h.url for h in hits] == ["https://x.io/a"]


async def test_searxng_raises_when_engines_failed_and_no_results():
    def handler(req):
        return httpx.Response(
            200,
            json={"results": [], "unresponsive_engines": [["duckduckgo", "CAPTCHA"]]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError, match=r"duckduckgo \(CAPTCHA\)"):
        await SearXNGProvider("http://sx", client=client).search("q")


async def test_searxng_empty_without_engine_failures_is_not_an_error():
    def handler(req):
        return httpx.Response(200, json={"results": [], "unresponsive_engines": []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert await SearXNGProvider("http://sx", client=client).search("q") == []


async def test_searxng_partial_engine_failure_still_returns_hits():
    def handler(req):
        return httpx.Response(
            200,
            json={
                "results": [{"title": "ok", "url": "https://x.io/a", "content": "c"}],
                "unresponsive_engines": [["brave", "timeout"]],
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    assert len(await SearXNGProvider("http://sx", client=client).search("q")) == 1


async def test_tavily_pins_cheap_settings_and_skips_fetch():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content), auth=req.headers["authorization"])
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "T",
                        "url": "https://t.io/1",
                        "content": "cancel the task on disconnect",
                        "score": 0.9,
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    prov = TavilyProvider("tvly-x", client=client)

    async def boom(urls):
        raise AssertionError("must not fetch pages for passage-returning providers")

    r = await WebSearch(prov, fetch_many=boom).search("cancel task")
    assert seen["search_depth"] == "basic" and seen["include_answer"] is False
    assert seen["include_raw_content"] is False and seen["auth"] == "Bearer tvly-x"
    assert r.passages[0].url == "https://t.io/1"


async def test_ssrf_guard():
    assert not await is_public_url("http://127.0.0.1:8080/x")
    assert not await is_public_url("http://192.168.1.10/")
    assert not await is_public_url("file:///etc/passwd")
    assert not await is_public_url("http://169.254.169.254/latest/meta-data")


def test_chunk_never_separates_heading_from_body_or_returns_heading_only():
    text = "## Intro\n\nBody of intro.\n\n### Key features\n\nFeature text here.\n\n## Trailing heading"
    chunks = chunk_text(text, max_chars=30, min_chars=1)
    assert any("### Key features\nFeature text here." in c for c in chunks)
    assert not any(c.strip().startswith("## Trailing") for c in chunks)
    assert all(any(ch.isalpha() for ch in c.replace("#", "")) for c in chunks)
    assert chunk_text("## Only a heading") == []


def _patch_ddgs(monkeypatch, outcomes):
    import ddgs

    from ideagent_search.providers import ddgs as provider_module

    calls = []

    class FakeDDGS:
        def text(self, query, max_results=8, timelimit=None):
            calls.append(query)
            outcome = outcomes[min(len(calls), len(outcomes)) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    monkeypatch.setattr(provider_module, "RETRY_DELAY_S", 0)
    return calls


async def test_ddgs_no_results_returns_empty_after_one_retry(monkeypatch):
    from ddgs.exceptions import DDGSException

    from ideagent_search import DDGSProvider

    calls = _patch_ddgs(monkeypatch, [DDGSException("No results found.")])
    assert await DDGSProvider().search("q") == []
    assert len(calls) == 2


async def test_ddgs_retry_recovers_and_other_errors_propagate(monkeypatch):
    from ddgs.exceptions import DDGSException, RatelimitException

    from ideagent_search import DDGSProvider

    rows = [{"title": "T", "href": "https://x.example/a", "body": "B"}]
    _patch_ddgs(monkeypatch, [DDGSException("No results found."), rows])
    hits = await DDGSProvider().search("q")
    assert [h.url for h in hits] == ["https://x.example/a"]

    _patch_ddgs(monkeypatch, [RatelimitException("slow down")])
    with pytest.raises(RatelimitException):
        await DDGSProvider().search("q")
    _patch_ddgs(monkeypatch, [DDGSException("boom")])
    with pytest.raises(DDGSException):
        await DDGSProvider().search("q")


async def test_ddgs_drops_unfetchable_redirect_stubs_and_retries(monkeypatch):
    from ideagent_search import DDGSProvider

    stubs = [{"title": "Y", "href": "/go/v1/abc", "body": "stub"}]
    good = [{"title": "T", "href": "https://x.example/a", "body": "B"}, *stubs]
    calls = _patch_ddgs(monkeypatch, [stubs, good])
    hits = await DDGSProvider().search("q")
    assert [h.url for h in hits] == [
        "https://x.example/a"
    ]  # retried past the stub-only answer
    assert len(calls) == 2

    calls = _patch_ddgs(monkeypatch, [stubs])
    assert await DDGSProvider().search("q") == []  # stubs only, even after the retry
    assert len(calls) == 2


async def test_ddgs_drops_sponsored_aclick_results_and_retries(monkeypatch):
    from ideagent_search import DDGSProvider

    ad = {
        "title": "Ad",
        "href": "https://www.bing.com/aclick?ld=abc",
        "body": "sponsored",
    }
    good = {"title": "T", "href": "https://x.example/a", "body": "B"}
    calls = _patch_ddgs(monkeypatch, [[ad], [ad, good]])
    hits = await DDGSProvider().search("q")
    assert [h.url for h in hits] == [
        "https://x.example/a"
    ]  # ad-only answer is retried, ad dropped
    assert len(calls) == 2


async def test_min_relative_drops_passages_far_below_the_best():
    class Hits:
        returns_passages = False

        async def search(self, query, max_results=8):
            return [
                SearchHit(
                    "Best",
                    "https://a.example/1",
                    "cancel websocket task disconnect cancel",
                ),
                SearchHit(
                    "Weak",
                    "https://b.example/2",
                    "cancel something else entirely unrelated words here",
                ),
            ]

    async def no_pages(urls):
        return {u: None for u in urls}

    query = "cancel websocket task disconnect"
    strict = await WebSearch(Hits(), fetch_many=no_pages, min_relative=0.9).search(
        query
    )
    loose = await WebSearch(Hits(), fetch_many=no_pages, min_relative=None).search(
        query
    )
    assert [p.url for p in strict.passages] == ["https://a.example/1"]
    assert len(loose.passages) == 2


class StaticHits:
    returns_passages = False

    def __init__(self, hits):
        self.hits = hits

    async def search(self, query, max_results=8):
        return self.hits


async def no_pages(urls):
    return {u: None for u in urls}


async def test_query_matching_nothing_returns_no_passages():
    hits = [
        SearchHit(
            "Cooking", "https://a.example/1", "Best cookie recipes and baking tips"
        ),
        SearchHit("Gardening", "https://b.example/2", "Grow tomatoes in raised beds"),
    ]
    r = await WebSearch(StaticHits(hits), fetch_many=no_pages).search("zzzxq qwpvv")
    assert r.passages == [] and r.tokens == 0
    assert "No relevant results" in r.to_markdown()


async def test_passage_returning_provider_is_trusted_even_without_word_overlap():
    class Passages:
        returns_passages = True

        async def search(self, query, max_results=8):
            return [
                SearchHit(
                    "Canberra", "https://t.io/1", "Canberra is the seat of government"
                )
            ]

    r = await WebSearch(Passages(), fetch_many=no_pages).search("zzzxq qwpvv")
    assert [p.url for p in r.passages] == ["https://t.io/1"]


def test_default_user_agent_carries_contact_url_for_wikimedia_robot_policy():
    ua = Fetcher().client.headers["user-agent"]
    assert "http" in ua


async def test_fetcher_counts_why_fetches_failed():
    def handler(req):
        if req.url.path == "/forbidden":
            return httpx.Response(403, text="no")
        return httpx.Response(200, headers={"content-type": "image/png"}, content=b"x")

    fetcher = Fetcher(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)), allow_private=True
    )
    got = await fetcher.fetch_many(["https://x.io/forbidden", "https://x.io/pic"])
    assert got == {"https://x.io/forbidden": None, "https://x.io/pic": None}
    assert fetcher.failures == {"http 403": 1, "content type": 1}


async def test_searxng_sends_time_range_only_when_freshness_is_set():
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        return httpx.Response(200, json={"results": []})

    prov = SearXNGProvider(
        "http://sx", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await prov.search("q")
    await prov.search("q", freshness="year")
    assert "time_range" not in seen[0] and seen[1]["time_range"] == "year"
    with pytest.raises(ValueError, match="freshness"):
        await prov.search("q", freshness="decade")


async def test_tavily_sends_time_range_when_freshness_is_set():
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"results": []})

    prov = TavilyProvider(
        "tvly-x", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    await prov.search("q")
    await prov.search("q", freshness="week")
    assert "time_range" not in seen[0] and seen[1]["time_range"] == "week"


async def test_pipeline_passes_freshness_to_provider_and_keeps_published_date():
    calls = []

    class Dated:
        returns_passages = False

        async def search(self, query, max_results=8, *, freshness=None):
            calls.append(freshness)
            return [
                SearchHit(
                    "PG release",
                    "https://pg.example/rel",
                    "postgresql latest release notes",
                    published="2026-11-13T10:33:56",
                )
            ]

    ws = WebSearch(Dated(), fetch_many=no_pages)
    r = await ws.search("latest postgresql release", freshness="year")
    await ws.search("latest postgresql release")
    assert calls == ["year", None]
    assert r.passages[0].published == "2026-11-13T10:33:56"
    assert r.to_dict()["results"][0]["published"] == "2026-11-13T10:33:56"


async def test_ddgs_maps_freshness_to_timelimit(monkeypatch):
    import ddgs

    from ideagent_search import DDGSProvider

    seen = []

    class FakeDDGS:
        def text(self, query, max_results=8, timelimit=None):
            seen.append(timelimit)
            return [{"title": "T", "href": "https://x.example/a", "body": "B"}]

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    await DDGSProvider().search("q")
    await DDGSProvider().search("q", freshness="month")
    assert seen == [None, "m"]


def test_lexical_ranker_ignores_filler_words_in_the_query():
    texts = [
        "Capital of Heat: the capital of the street is the one of the",
        "Canberra is the capital of Australia",
    ]
    s = LexicalRanker().rank("what is the capital of australia", texts)
    assert s[1] > s[0]


def test_lexical_ranker_still_scores_a_query_made_only_of_filler_words():
    s = LexicalRanker().rank("what is the", ["what is the answer", "cookies"])
    assert s[0] > 0 and s[1] == 0


def test_blend_keeps_a_top_engine_result_near_the_front():
    order = _blend_with_engine_order([3, 0, 1, 2])  # our snippet ranking, best first
    assert sorted(order) == [0, 1, 2, 3]
    assert order[0] == 0  # engine's #1 outranks our #2 pick when ranked 2nd by us


def _three_hits():
    suffixes = {
        "a": "alpha",
        "b": "bravo",
        "c": "charlie",
    }  # same length, so equal snippet scores

    class Hits:
        returns_passages = False

        async def search(self, query, max_results=8):
            return [
                SearchHit(
                    "WS",
                    f"https://{k}.example/{k}",
                    f"cancel task websocket disconnect {v}",
                )
                for k, v in suffixes.items()
            ]

    return Hits()


async def test_pipeline_tries_a_spare_page_when_the_best_one_cannot_be_fetched():
    requested = []

    async def fetch(urls):
        requested.extend(urls)
        return {u: (DOC if "b.example" in u else None) for u in urls}

    r = await WebSearch(
        _three_hits(), fetch_many=fetch, fetch_top=1, min_relative=None
    ).search("cancel task")
    assert requested == ["https://a.example/a", "https://b.example/b"]
    assert r.pages_fetched == 1
    assert any("WebSocketDisconnect" in p.text for p in r.passages)


async def test_snippets_stand_in_only_for_pages_that_failed_to_load():
    async def fetch(urls):
        return {u: (DOC if "b.example" in u else None) for u in urls}

    r = await WebSearch(
        _three_hits(), fetch_many=fetch, fetch_top=1, min_relative=None
    ).search("cancel task")
    urls = {p.url for p in r.passages}
    assert "https://a.example/a" in urls  # fetch failed: its snippet is all we have
    assert "https://b.example/b" in urls  # fetched page
    assert (
        "https://c.example/c" not in urls
    )  # never tried: a 150-character blurb adds only noise
