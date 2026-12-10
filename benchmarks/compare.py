"""Head-to-head: Tavily vs SearXNG through the same WebSearch pipeline, scored on gold keywords.

Search hits and fetched pages are cached in /private/tmp, so Tavily credits are only spent the
first time a query is seen (1 credit per query, basic depth). Re-runs and SearXNG tuning are offline.

    python benchmarks/compare.py            # needs SearXNG on :8080 and TAVILY_API_KEY on the first run
    python benchmarks/compare.py -v         # also print per-query rows
"""

import asyncio
import json
import pathlib
import sys
import warnings

import httpx

warnings.filterwarnings("ignore")
from envkey import read_env_key

from ideagent_search import (
    DDGSProvider,
    EmbeddingRanker,
    FastEmbedder,
    Fetcher,
    LexicalRanker,
    SearchHit,
    SearXNGProvider,
    TavilyProvider,
    WebSearch,
    estimate_tokens,
)

CACHE = pathlib.Path("/private/tmp/compare_cache.json")
# query -> gold terms. A passage is "good" if it contains any term; coverage = share of terms found in the answer.
QUERIES = {
    "Kotlin deepagent framework like langchain deepagents": [
        "koog",
        "agents.kt",
        "spring ai",
        "atmosphere",
    ],
    "framework to build an AI coding agent plugin for IntelliJ PyCharm and a VS Code extension": [
        "koog",
        "langchain4j",
        "chat participant",
        "agent client protocol",
        "language model api",
    ],
    "cancel asyncio task when fastapi websocket disconnects": [
        "websocketdisconnect",
        "cancel",
    ],
    "python httpx timeout configuration connect read": ["timeout(", "connect", "read="],
    "sqlite enable WAL mode journal_mode": ["journal_mode", "wal"],
    "how to reduce llm token usage in rag pipelines": ["token", "chunk"],
    "what is the capital of australia": ["canberra"],
    "python 3.13 free-threaded build how to enable": ["free-threaded", "disable-gil"],
    "sqlalchemy 2.0 asyncio session example": ["asyncsession", "create_async_engine"],
    "how to enable row level security in postgresql": [
        "create policy",
        "enable row level security",
    ],
}
# Facet split of a multi-topic query: one sub-query per platform, no framework names (they are the gold).
SPLITS = {
    "framework to build an AI coding agent plugin for IntelliJ PyCharm and a VS Code extension": [
        "best AI agent framework for IntelliJ PyCharm plugin development",
        "best framework to build an AI coding agent VS Code extension",
    ],
}
SETTINGS = {"max_tokens": 800, "passages_per_url": 2, "chunk_chars": 600}
SEARXNG_CONFIGS = {
    "default": {},
    "rel0.6": {"min_relative": 0.6},
    "fetch_top=4": {"fetch_top": 4},
    "trim0.3": {"trim_relative": 0.3},
    "trim0.5": {"trim_relative": 0.5},
    "trim0.5 ctx1": {"trim_relative": 0.5, "trim_context": 1},
    "trim0.7": {"trim_relative": 0.7},
}
# Cosine scores are bunched together, so min_relative must be much higher than for BM25.
EMBED_CONFIGS = {
    "rel0.85": {"min_relative": 0.85},
    # AgentWebSearch.default() settings (its 0.70 cosine floor is omitted: every query here is a real one)
    "rel0.85 trim0.7 tok500": {
        "min_relative": 0.85,
        "trim_relative": 0.7,
        "max_tokens": 500,
    },
    "rel0.9": {"min_relative": 0.9},
    "rel0.9 trim0.5": {"min_relative": 0.9, "trim_relative": 0.5},
    "rel0.9 trim0.7": {"min_relative": 0.9, "trim_relative": 0.7},
}
TAVILY_URL = "https://api.tavily.com/search"
SCORE_BY_TEXT: dict[
    str, float
] = {}  # passage text -> Tavily's score, filled by CachedProvider.search
CHUNK_SEPARATOR = (
    " [...] "  # how Tavily joins the several chunks of one page at advanced depth
)
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {"hits": {}, "pages": {}}
# Older caches did not keep Tavily's own score: drop those entries so they are fetched again.
if any(
    len(row) < 5 for rows in cache["hits"].get("tavily", {}).values() for row in rows
):
    cache["hits"].pop("tavily")
fetcher = Fetcher()


async def tavily_advanced(query: str, max_results: int) -> list[SearchHit]:
    """Advanced depth (2 credits): Tavily itself picks the best chunks of each page."""
    body = {
        "query": query,
        "search_depth": "advanced",
        "max_results": max_results,
        "chunks_per_source": 3,
        "include_answer": False,
        "include_raw_content": False,
    }
    headers = {"Authorization": f"Bearer {read_env_key('TAVILY_API_KEY')}"}
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(TAVILY_URL, json=body, headers=headers)
    r.raise_for_status()
    return [
        SearchHit(
            x.get("title", ""),
            x.get("url", ""),
            x.get("content", ""),
            score=x.get("score"),
            published=x.get("published_date"),
        )
        for x in r.json().get("results", [])
    ]


class CachedProvider:
    """Wraps a provider; the real one is only built (and called) on a cache miss.

    `name` is the cache key: "tavily" (basic depth), "tavily_adv" (advanced depth) or "searxng".
    `split` turns each multi-chunk Tavily result into one passage per chunk.
    """

    def __init__(self, name: str, split: bool = False):
        self.name = name
        self.split = split
        self.returns_passages = name.startswith("tavily")

    async def _live(self, query: str, max_results: int) -> list[SearchHit]:
        if self.name == "tavily":
            return await TavilyProvider(read_env_key("TAVILY_API_KEY")).search(
                query, max_results
            )
        if self.name == "tavily_adv":
            return await tavily_advanced(query, max_results)
        if self.name == "ddgs":
            return await DDGSProvider().search(query, max_results)
        return await SearXNGProvider("http://127.0.0.1:8080").search(query, max_results)

    async def search(self, query, max_results=8):
        store = cache["hits"].setdefault(self.name, {})
        if query not in store:
            hits = await self._live(query, max_results)
            store[query] = [
                [h.title, h.url, h.snippet, h.published, h.score] for h in hits
            ]
        hits = [
            SearchHit(
                title=t, url=u, snippet=s, published=p, score=sc, source=self.name
            )
            for t, u, s, p, sc in (
                row + [None] * (5 - len(row)) for row in store[query]
            )
        ]
        if self.split:
            hits = [
                SearchHit(
                    h.title,
                    h.url,
                    chunk,
                    score=h.score,
                    published=h.published,
                    source=h.source,
                )
                for h in hits
                for chunk in h.snippet.split(CHUNK_SEPARATOR)
                if chunk.strip()
            ]
        for h in hits:
            SCORE_BY_TEXT[h.snippet.strip()] = h.score or 0.0
        return hits


class MemoEmbedder:
    """FastEmbedder with every vector kept in /private/tmp, so repeated configs embed each text once."""

    PATH = pathlib.Path("/private/tmp/compare_embed.json")

    def __init__(self):
        self._inner: FastEmbedder | None = None  # loaded on first miss
        self._vecs: dict[str, list[float]] = (
            json.loads(self.PATH.read_text()) if self.PATH.exists() else {}
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if t not in self._vecs))
        if missing:
            self._inner = self._inner or FastEmbedder()
            self._vecs.update(
                zip(
                    missing,
                    ([round(x, 5) for x in v] for v in self._inner.embed(missing)),
                )
            )
        return [self._vecs[t] for t in texts]

    def save(self) -> None:
        self.PATH.write_text(json.dumps(self._vecs))


class ProviderScoreRanker:
    """Ranks Tavily passages by Tavily's own relevance score (looked up by passage text).

    `bm25_weight` > 0 mixes in BM25 (scaled so its best passage is 1.0), which also orders chunks of one page.
    """

    def __init__(self, bm25_weight: float = 0.0):
        self.bm25_weight = bm25_weight
        self.bm25 = LexicalRanker()

    def rank(self, query, texts):
        own = [SCORE_BY_TEXT.get(t, 0.0) for t in texts]
        if not self.bm25_weight:
            return own
        lexical = self.bm25.rank(query, texts)
        top = max(lexical) or 1.0
        return [
            (1 - self.bm25_weight) * o + self.bm25_weight * b / top
            for o, b in zip(own, lexical)
        ]


async def cached_fetch(urls):
    missing = [u for u in urls if u not in cache["pages"]]
    if missing:
        got = await fetcher.fetch_many(missing)
        cache["pages"].update({u: got.get(u) for u in missing})
    return {u: cache["pages"][u] for u in urls}


async def search_split(ws: WebSearch, query: str, split: bool):
    """One search, or one per facet sub-query with the token budget shared; passages merged, best first."""
    subs = SPLITS.get(query, [query]) if split else [query]
    passages, seen = [], set()
    for sub in subs:
        r = await ws.search(sub, max_tokens=ws.max_tokens // len(subs))
        passages += [p for p in r.passages if not (p.text in seen or seen.add(p.text))]
    passages.sort(key=lambda p: p.score, reverse=True)
    return passages


async def run(
    label: str,
    provider: CachedProvider,
    verbose: bool,
    ranker=None,
    split=False,
    **overrides,
) -> None:
    tokens = passages = any_hit = top1 = good = noise_tokens = 0
    coverage = 0.0
    for query, gold in QUERIES.items():
        ws = WebSearch(
            provider,
            ranker or LexicalRanker(),
            fetch_many=cached_fetch,
            **{**SETTINGS, **overrides},
        )
        chosen = await search_split(ws, query, split)
        low = [p.text.lower() for p in chosen]
        found = sum(any(g in t for t in low) for g in gold) / len(gold)
        tokens += sum(p.tokens for p in chosen)
        passages += len(low)
        any_hit += any(g in t for t in low for g in gold)
        top1 += bool(low) and any(g in low[0] for g in gold)
        good += sum(any(g in t for g in gold) for t in low)
        coverage += found
        noise_tokens += sum(
            estimate_tokens(t) for t in low if not any(g in t for g in gold)
        )
        if verbose:
            print(
                f"    {query[:48]:48} tok={sum(p.tokens for p in chosen):4} n={len(low)} top1={bool(low) and any(g in low[0] for g in gold)!s:5} cov={found:.2f}"
            )
            if "-vv" in sys.argv:
                for p in chosen[:4]:
                    print(f"        {p.score:6.2f} {p.url[:60]} {p.text[:90]!r}")
    n = len(QUERIES)
    print(
        f"{label:22} tokens={tokens:5} passages={passages:3} gold_any={any_hit}/{n} gold_top1={top1}/{n} "
        f"precision={good / max(passages, 1):.2f} coverage={coverage / n:.2f} "
        f"noise={noise_tokens / max(tokens, 1):.0%} cov_per_1k_tok={coverage / max(tokens, 1) * 1000:.2f}"
    )


TAVILY_VARIANTS = [  # (label, provider, ranker); ranker None = our default BM25
    ("tavily basic bm25", CachedProvider("tavily"), None),
    ("tavily basic own-score", CachedProvider("tavily"), ProviderScoreRanker()),
    (
        "tavily basic mix50",
        CachedProvider("tavily"),
        ProviderScoreRanker(bm25_weight=0.5),
    ),
    ("tavily adv bm25", CachedProvider("tavily_adv"), None),
    ("tavily adv split bm25", CachedProvider("tavily_adv", split=True), None),
    ("tavily adv own-score", CachedProvider("tavily_adv"), ProviderScoreRanker()),
    (
        "tavily adv split mix50",
        CachedProvider("tavily_adv", split=True),
        ProviderScoreRanker(bm25_weight=0.5),
    ),
]


async def main() -> None:
    verbose = any(a.startswith("-v") for a in sys.argv[1:])
    free_only = (
        "--free" in sys.argv
    )  # SearXNG + DDGS only: no Tavily key or credits needed
    try:
        for label, provider, ranker in [] if free_only else TAVILY_VARIANTS:
            await run(label, provider, verbose, ranker)
        for label, overrides in SEARXNG_CONFIGS.items():
            await run(
                f"searxng {label}", CachedProvider("searxng"), verbose, **overrides
            )
        for label, overrides in SEARXNG_CONFIGS.items():
            if label.startswith(("default", "trim")):
                await run(f"ddgs {label}", CachedProvider("ddgs"), verbose, **overrides)
        if (
            "--embed" in sys.argv
        ):  # needs `pip install ideagent_search[embed]`; the model downloads on first use
            embedder = MemoEmbedder()
            ranker = EmbeddingRanker(embedder, min_floor=0.0)
            try:
                for name in ("searxng", "ddgs"):
                    for label, overrides in EMBED_CONFIGS.items():
                        await run(
                            f"{name} emb {label}",
                            CachedProvider(name),
                            verbose,
                            ranker,
                            **overrides,
                        )
                        if label.startswith("rel0.9"):
                            await run(
                                f"{name} emb {label} SPLIT",
                                CachedProvider(name),
                                verbose,
                                ranker,
                                split=True,
                                **overrides,
                            )
            finally:
                embedder.save()
    finally:
        CACHE.write_text(json.dumps(cache))
        await fetcher.aclose()


asyncio.run(main())
