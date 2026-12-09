"""Step 1: search each query once and cache the candidate passages offline in pool.json.

Candidates are the 600-char chunks of the top PAGES_PER_QUERY pages (in provider order, not
re-ranked, so the pool is not biased towards any ranker), plus the snippet of every hit.
Re-running skips queries already in pool.json.
"""

import asyncio
import hashlib
import json
import pathlib
import warnings

warnings.filterwarnings("ignore")
from ideagent_search import DDGSProvider, Fetcher, chunk_text, extract_page

HERE = pathlib.Path(__file__).parent
POOL = HERE / "pool.json"
MAX_HITS, PAGES_PER_QUERY, CHUNK_CHARS = 8, 6, 600


def passage_id(url: str, text: str) -> str:
    return hashlib.sha1(f"{url}\n{text}".encode()).hexdigest()[:8]


async def collect(query: str, provider: DDGSProvider, fetcher: Fetcher) -> list[dict]:
    hits = await provider.search(query, MAX_HITS)
    pages = await fetcher.fetch_many([h.url for h in hits[:PAGES_PER_QUERY]])
    out: list[dict] = []
    for h in hits:
        page = extract_page(pages[h.url], h.url) if pages.get(h.url) else None
        texts = chunk_text(page.text, CHUNK_CHARS) if page else [h.snippet.strip()]
        for t in filter(None, texts):
            out.append(
                {"id": passage_id(h.url, t), "url": h.url, "title": h.title, "text": t}
            )
    return out


async def main() -> None:
    queries = [
        q
        for group in json.loads((HERE / "queries.json").read_text()).values()
        for q in group
    ]
    pool = json.loads(POOL.read_text()) if POOL.exists() else {}
    provider, fetcher = DDGSProvider(), Fetcher()
    for q in queries:
        if q in pool:
            continue
        try:
            pool[q] = await collect(q, provider, fetcher)
        except Exception as e:  # noqa: BLE001  # report and carry on; re-run to retry
            print(f"! {q}: {type(e).__name__}: {e}")
            continue
        if not pool[q]:  # transient empty result from the engine: do not cache it
            del pool[q]
            print(f"! {q}: no passages, will retry on next run")
            continue
        print(f"{len(pool[q]):4} passages  {q}")
        POOL.write_text(json.dumps(pool, indent=1))
        await asyncio.sleep(2)  # be polite to DDG
    await fetcher.aclose()


asyncio.run(main())
