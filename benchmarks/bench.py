"""Reproducible benchmark: caches search hits + page HTML on first run, then compares configs offline."""

import asyncio
import json
import os
import pathlib
import warnings

warnings.filterwarnings("ignore")
from ideagent_search import (
    DDGSProvider,
    EmbeddingRanker,
    FastEmbedder,
    Fetcher,
    HybridRanker,
    LexicalRanker,
    SearchHit,
    SearXNGProvider,
    WebSearch,
)

# BENCH_PROVIDER=ddgs|searxng selects the search backend (each has its own cache); BENCH_EMBED=1 adds embedding runs.
PROVIDER = os.environ.get("BENCH_PROVIDER", "ddgs")
CACHE = pathlib.Path(
    "/private/tmp/bench_cache.json"
    if PROVIDER == "ddgs"
    else f"/private/tmp/bench_cache_{PROVIDER}.json"
)
QUERIES = {
    "kotlin deep agent framework like langchain deepagents": [
        "koog",
        "agents.kt",
        "spring ai",
    ],
    "cancel asyncio task when fastapi websocket disconnects": [
        "websocketdisconnect",
        "cancel",
    ],
    "python httpx timeout configuration connect read": ["timeout(", "connect", "read="],
    "sqlite enable WAL mode journal_mode": ["journal_mode", "wal"],
    "how to reduce llm token usage in rag pipelines": ["token", "chunk"],
}
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {"hits": {}, "pages": {}}


class CachedProvider:
    returns_passages = False

    def __init__(self):
        self.inner = (
            SearXNGProvider("http://127.0.0.1:8080")
            if PROVIDER == "searxng"
            else DDGSProvider()
        )

    async def search(self, query, max_results=8):
        if query not in cache["hits"]:
            hits = await self.inner.search(query, max_results)
            cache["hits"][query] = [[h.title, h.url, h.snippet] for h in hits]
        return [SearchHit(*h) for h in cache["hits"][query]]


fetcher = Fetcher()


async def cached_fetch(urls):
    missing = [u for u in urls if u not in cache["pages"]]
    if missing:
        got = await fetcher.fetch_many(missing)
        cache["pages"].update({u: got.get(u) for u in missing})
    return {u: cache["pages"][u] for u in urls}


CONFIGS = {
    "default(old)": {},
    **{
        f"t800/p2/c600/rel{r}": {
            "max_tokens": 800,
            "passages_per_url": 2,
            "chunk_chars": 600,
            "min_relative": r,
        }
        for r in (0.25, 0.4, 0.55, 0.7)
    },
}


async def run(label, kw, ranker=None):
    tot_tok = tot_pass = hit = top = good = 0
    cov = 0.0
    for q, gold in QUERIES.items():
        ws = WebSearch(
            CachedProvider(), ranker or LexicalRanker(), fetch_many=cached_fetch, **kw
        )
        try:
            r = await ws.search(q)
        except Exception as e:  # noqa: BLE001  # report, never hide
            print(f"  ! {q[:30]}: {type(e).__name__}: {e}")
            continue
        low = [p.text.lower() for p in r.passages]
        tot_tok += r.tokens
        tot_pass += len(r.passages)
        hit += any(g in t for t in low for g in gold)
        top += bool(low) and any(g in low[0] for g in gold)
        good += sum(any(g in t for g in gold) for t in low)
        cov += sum(any(g in t for t in low) for g in gold) / len(gold)
    print(
        f"{label:28} tokens={tot_tok:5} passages={tot_pass:3} gold_any={hit}/{len(QUERIES)} gold_top1={top}/{len(QUERIES)} precision={good / max(tot_pass, 1):.2f} coverage={cov / len(QUERIES):.2f}"
    )


async def main():
    for name, kw in CONFIGS.items():
        await run(f"lexical/{name}", kw)
    if os.environ.get("BENCH_EMBED") != "1":
        CACHE.write_text(json.dumps(cache))
        await fetcher.aclose()
        return
    embedder = FastEmbedder()
    base = {"max_tokens": 800, "passages_per_url": 2, "chunk_chars": 600}
    for rel in (
        0.4,
        0.85,
        0.9,
    ):  # cosine scores sit in a narrow band, so useful cutoffs are much higher than BM25's
        await run(
            f"embedding/rel{rel}",
            dict(base, min_relative=rel),
            EmbeddingRanker(embedder, min_floor=0.0),
        )
    for alpha in (0.5, 0.7):
        for rel in (0.4, 0.55, 0.7, 0.85):
            await run(
                f"hybrid a{alpha}/rel{rel}",
                dict(base, min_relative=rel),
                HybridRanker(embedder, alpha=alpha, min_floor=0.0),
            )
    CACHE.write_text(json.dumps(cache))
    await fetcher.aclose()


asyncio.run(main())
