import asyncio
import sys
import time

from ideagent_search import DDGSProvider, SearXNGProvider, WebSearch

QUERIES = [
    "fastapi websocket cancel task on disconnect",
    "python 3.13 free-threaded build how to enable",
    "what is the capital of australia",
    "sqlalchemy 2.0 asyncio session example",
    "latest stable release of postgresql",
    "zzzxq qwpvv nonsense token",
]


async def run(name, provider):
    ws = WebSearch(provider)
    print(f"\n===== {name} =====")
    for q in QUERIES:
        t = time.perf_counter()
        try:
            r = await ws.search(q)
        except Exception as e:  # noqa: BLE001  # report, never hide
            print(f"[ERR ] {q!r}: {type(e).__name__}: {e}")
            continue
        dt = time.perf_counter() - t
        list(dict.fromkeys(p.url for p in r.passages))
        print(
            f"[{dt:5.1f}s] {q!r}: passages={len(r.passages)} tokens={r.tokens} fetched={r.pages_fetched}"
        )
        for p in r.passages[:3]:
            print(f"     {p.score:6.2f} {p.url}\n            {p.text[:110]!r}")
        if not r.passages:
            print("     (no passages)")
    await ws.aclose()
    await provider.client.aclose() if hasattr(provider, "client") else None


async def main():
    which = sys.argv[1]
    if which == "searxng":
        await run("searxng", SearXNGProvider("http://localhost:8080"))
    else:
        await run("ddgs", DDGSProvider())


asyncio.run(main())
