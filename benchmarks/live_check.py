"""Live smoke test: run real queries through WebSearch and print timing, tokens and top passages.

python benchmarks/live_check.py searxng   # needs SearXNG on localhost:8080
python benchmarks/live_check.py ddgs      # needs ideagent_search[ddgs]
python benchmarks/live_check.py tavily    # needs TAVILY_API_KEY in env or .env; 7 credits per run
"""

import asyncio
import sys
import time

from envkey import read_env_key

from ideagent_search import DDGSProvider, SearXNGProvider, TavilyProvider, WebSearch

QUERIES = [
    "fastapi websocket cancel task on disconnect",
    "python 3.13 free-threaded build how to enable",
    "what is the capital of australia",
    "sqlalchemy 2.0 asyncio session example",
    "latest stable release of postgresql",
    "zzzxq qwpvv nonsense token",
]
FRESH_QUERY = "latest stable release of postgresql"


async def run(name: str, provider) -> None:
    ws = WebSearch(provider)
    print(f"\n===== {name} =====")
    for q, freshness in [(q, None) for q in QUERIES] + [(FRESH_QUERY, "year")]:
        start = time.perf_counter()
        try:
            r = await ws.search(q, freshness=freshness)
        except Exception as e:  # noqa: BLE001  # report, never hide
            print(f"[ERR ] {q!r}: {type(e).__name__}: {e}")
            continue
        elapsed = time.perf_counter() - start
        label = f"{q!r} freshness={freshness}" if freshness else repr(q)
        print(
            f"[{elapsed:5.1f}s] {label}: passages={len(r.passages)} tokens={r.tokens} fetched={r.pages_fetched}"
        )
        for p in r.passages[:3]:
            print(f"     {p.score:6.2f} {p.url}\n            {p.text[:110]!r}")
        if not r.passages:
            print("     (no passages)")
    print(f"fetch failures: {dict(ws._fetcher.failures) if ws._fetcher else {}}")
    await ws.aclose()


async def main() -> None:
    if sys.argv[1] == "searxng":
        await run("searxng", SearXNGProvider("http://localhost:8080"))
    elif (
        sys.argv[1] == "tavily"
    ):  # costs 1 credit per query (basic depth): 7 credits per run
        await run("tavily", TavilyProvider(read_env_key("TAVILY_API_KEY")))
    else:
        await run("ddgs", DDGSProvider())


asyncio.run(main())
