"""Held-out verification of the optimised library on queries_v3.json (queries never used for tuning).

  python verify_v3.py collect   live search once (cached in /private/tmp), run every config on the SAME
                                hits and pages, write the blind labelling sheet labelled/v3_sheet.json
  python verify_v3.py score     score every config against labelled/v3_labels.json ({query: {id: 0|1|2}})

Grades (2 = answers the query, 1 = on topic but does not answer, 0 = irrelevant / boilerplate) are judged
per returned passage, without knowing which config produced it: the sheet is shuffled and has no config.
Queries without an expected answer ("nonsense") must return no passages.
"""

import asyncio
import hashlib
import json
import math
import pathlib
import random
import sys
import warnings

warnings.filterwarnings("ignore")
from ideagent_search import (
    AgentWebSearch,
    CompositeProvider,
    DDGSProvider,
    EmbeddingRanker,
    FastEmbedder,
    Fetcher,
    LexicalRanker,
    SearchHit,
    SearXNGProvider,
    WebSearch,
)

LABELLED = pathlib.Path(__file__).parent / "labelled"
QUERIES, SHEET, LABELS = (
    LABELLED / "queries_v3.json",
    LABELLED / "v3_sheet.json",
    LABELLED / "v3_labels.json",
)
CACHE = pathlib.Path("/private/tmp/v3_cache.json")
EMBED_CACHE = pathlib.Path("/private/tmp/v3_embed.json")
RUNS = pathlib.Path("/private/tmp/v3_runs.json")
K = 5
POLITE_DELAY_S = 2


def passage_id(url: str, text: str) -> str:
    return hashlib.sha1(f"{url}\n{text}".encode()).hexdigest()[:8]


class MemoEmbedder:
    """Embeds every text once, on disk, so re-runs are offline and fast."""

    def __init__(self):
        self._inner: FastEmbedder | None = None
        self._vecs: dict[str, list[float]] = (
            json.loads(EMBED_CACHE.read_text()) if EMBED_CACHE.exists() else {}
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
        EMBED_CACHE.write_text(json.dumps(self._vecs))


class CachedProvider:
    """Caches hits per (freshness, query), so all configs see identical results and only the pipeline differs."""

    returns_passages = False

    def __init__(self, inner, cache: dict):
        self.inner, self.cache = inner, cache

    async def search(
        self, query: str, max_results: int = 8, *, freshness: str | None = None
    ) -> list[SearchHit]:
        key = f"{freshness or ''}|{query}"
        if key not in self.cache["hits"]:
            kw = {"freshness": freshness} if freshness else {}
            hits = await self.inner.search(query, max_results, **kw)
            if not hits:  # transient empty result: do not cache it, so a re-run retries
                return []
            self.cache["hits"][key] = [
                [h.title, h.url, h.snippet, h.published, h.source] for h in hits
            ]
            CACHE.write_text(json.dumps(self.cache))
            await asyncio.sleep(POLITE_DELAY_S)
        return [
            SearchHit(*h[:3], published=h[3], source=h[4])
            for h in self.cache["hits"][key]
        ]


def make_cached_fetch(fetcher: Fetcher, cache: dict):
    async def cached_fetch(urls: list[str]) -> dict[str, str | None]:
        missing = [u for u in urls if u not in cache["pages"]]
        if missing:
            got = await fetcher.fetch_many(missing)
            cache["pages"].update({u: got.get(u) for u in missing})
            CACHE.write_text(json.dumps(cache))
        return {u: cache["pages"][u] for u in urls}

    return cached_fetch


def make_configs(provider: CachedProvider, fetch_many, embedder: MemoEmbedder) -> dict:
    emb = EmbeddingRanker(embedder, min_floor=0.0)
    emb_floor = EmbeddingRanker(embedder, min_floor=0.70)
    shipped = AgentWebSearch.default(embedder=embedder, fetch_many=fetch_many)
    shipped.provider = provider  # same cached hits for every config
    return {
        "A WebSearch BM25 (old default, ref)": WebSearch(
            provider, LexicalRanker(), fetch_many=fetch_many
        ),
        "C AgentWebSearch (shipped default, BM25)": AgentWebSearch(
            provider, fetch_many=fetch_many
        ),
        "D AgentWebSearch emb rel0.9": AgentWebSearch(
            provider, emb, fetch_many=fetch_many, min_relative=0.9, recency_penalty=0.0
        ),
        "E AgentWebSearch emb rel0.9 floor0.70": AgentWebSearch(
            provider,
            emb_floor,
            fetch_many=fetch_many,
            min_relative=0.9,
            recency_penalty=0.0,
        ),
        "F E + recency_penalty 0.3": AgentWebSearch(
            provider,
            emb_floor,
            fetch_many=fetch_many,
            min_relative=0.9,
            recency_penalty=0.3,
        ),
        "S AgentWebSearch.default() as shipped": shipped,
        "G E + recency_penalty 0.6": AgentWebSearch(
            provider,
            emb_floor,
            fetch_many=fetch_many,
            min_relative=0.9,
            recency_penalty=0.6,
        ),
    }


async def collect() -> None:
    groups = json.loads(QUERIES.read_text())
    queries = [q for qs in groups.values() for q in qs]
    cache = (
        json.loads(CACHE.read_text()) if CACHE.exists() else {"hits": {}, "pages": {}}
    )
    fetcher, embedder = Fetcher(), MemoEmbedder()
    composite = CompositeProvider(
        [SearXNGProvider("http://127.0.0.1:8080"), DDGSProvider()]
    )
    provider = CachedProvider(composite, cache)
    configs = make_configs(provider, make_cached_fetch(fetcher, cache), embedder)

    runs: dict[str, dict[str, dict]] = {name: {} for name in configs}
    for name, ws in configs.items():
        for q in queries:
            try:
                r = await ws.search(q)
            except Exception as e:  # noqa: BLE001  # report, never hide
                print(f"! {name} | {q}: {type(e).__name__}: {e}")
                continue
            runs[name][q] = {
                "tokens": r.tokens,
                "pages_fetched": r.pages_fetched,
                "passages": [
                    {
                        "id": passage_id(p.url, p.text),
                        "url": p.url,
                        "title": p.title,
                        "text": p.text,
                        "published": p.published,
                        "tokens": p.tokens,
                    }
                    for p in r.passages
                ],
            }
            print(
                f"{name[:34]:34} {len(r.passages):2} passages {r.tokens:4} tok  {q}",
                flush=True,
            )
    RUNS.write_text(json.dumps(runs, indent=1))
    embedder.save()

    rng = random.Random(0)
    sheet: dict[str, list[dict]] = {}
    for q in queries:
        rows = {
            p["id"]: p
            for run in runs.values()
            for p in run.get(q, {}).get("passages", [])
        }
        sheet[q] = rng.sample(list(rows.values()), len(rows))
    SHEET.write_text(json.dumps(sheet, indent=1))
    print(f"sheet: {sum(len(v) for v in sheet.values())} passages to label -> {SHEET}")
    await fetcher.aclose()
    await composite_close(composite)


async def composite_close(composite: CompositeProvider) -> None:
    for p in composite.providers:
        client = getattr(p, "client", None)
        if client is not None:
            await client.aclose()


def dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def score() -> None:
    groups = json.loads(QUERIES.read_text())
    runs = json.loads(RUNS.read_text())
    labels = json.loads(LABELS.read_text())
    unlabelled = [
        (q, p["id"])
        for run in runs.values()
        for q, r in run.items()
        for p in r["passages"]
        if p["id"] not in labels.get(q, {})
    ]
    if unlabelled:
        raise SystemExit(
            f"{len(unlabelled)} returned passages have no label, e.g. {unlabelled[:3]}"
        )

    print(
        f"{'config':42} {'group':9} {'n/q':>4} {'tok/q':>6} {'P':>5} {'useful':>6} {'top1':>5} {'ans':>5} {'nDCG@5':>7} {'empty':>5}"
    )
    scored_groups = [(g, qs) for g, qs in groups.items() if g != "nonsense"]
    scored_groups.append(("ALL", [q for g, qs in scored_groups for q in qs]))
    for name, run in runs.items():
        for group, queries in scored_groups:
            rows = []
            for q in queries:
                ps = run.get(q, {}).get("passages", [])
                grades = [labels[q][p["id"]] for p in ps]
                toks = [p["tokens"] for p in ps]
                ideal = sorted(
                    {
                        p["id"]: labels[q][p["id"]]
                        for cfg in runs.values()
                        for p in cfg.get(q, {}).get("passages", [])
                    }.values(),
                    reverse=True,
                )[:K]
                rows.append(
                    {
                        "n": len(ps),
                        "tok": sum(toks),
                        "good": sum(g >= 1 for g in grades),
                        "useful_tok": sum(t for g, t in zip(grades, toks) if g == 2),
                        "top1": bool(grades) and grades[0] == 2,
                        "ans": 2 in grades,
                        "ndcg": dcg(grades[:K]) / dcg(ideal) if dcg(ideal) else 0.0,
                        "empty": not ps,
                    }
                )
            n = len(rows)
            tot_n, tot_tok = sum(r["n"] for r in rows), sum(r["tok"] for r in rows)
            print(
                f"{name:42} {group:9} {tot_n / n:4.1f} {tot_tok / n:6.0f} "
                f"{sum(r['good'] for r in rows) / max(tot_n, 1):5.2f} "
                f"{sum(r['useful_tok'] for r in rows) / max(tot_tok, 1):6.2f} "
                f"{sum(r['top1'] for r in rows) / n:5.2f} {sum(r['ans'] for r in rows) / n:5.2f} "
                f"{sum(r['ndcg'] for r in rows) / n:7.3f} {sum(r['empty'] for r in rows):>5}"
            )
        nonsense = [run.get(q, {}).get("passages", []) for q in groups["nonsense"]]
        print(f"{name:42} nonsense  passages returned: {[len(p) for p in nonsense]}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "collect":
        asyncio.run(collect())
    elif mode == "score":
        score()
    else:
        raise SystemExit(__doc__)
