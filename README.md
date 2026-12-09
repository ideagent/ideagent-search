# ideagent-search

Token-frugal web search and passage retrieval for autonomous LLM agents. Returns only the concise passages that answer the query, within a tight token budget, instead of whole pages or noisy snippets.

    search (SearXNG, DDGS only as fallback; or RRF fusion of several engines)
           -> pick pages (snippet rank blended with engine order)
           -> fetch (parallel, SSRF-safe, bot-block avoidance)
           -> clean (trafilatura text and publication date)
           -> chunk -> rank (BM25, embedding, or hybrid)
           -> extractive sentence trimming (query-relevant sentences only)
           -> dedupe and pack to the token budget

## Install

    pip install ideagent_search                  # BM25 ranking, SearXNG / Tavily providers
    pip install "ideagent_search[ddgs]"          # + DuckDuckGo provider
    pip install "ideagent_search[embed]"         # + local embedding ranker (fastembed)
    pip install "ideagent_search[embed,ddgs]"    # everything `AgentWebSearch.default()` needs

Python 3.10+.

## Quick start for agents: `AgentWebSearch.default()`

```python
from ideagent_search import AgentWebSearch

async with AgentWebSearch.default() as ws:  # SearXNG on http://localhost:8080
    result = await ws.search("latest python release")
    print(result.to_markdown())  # or result.to_dict() for structured tools

# SearXNG somewhere else:
ws = AgentWebSearch.default(searxng_url="http://searxng:8080")
```

What `default()` sets up:

- **Provider**: `CompositeProvider(SearXNGProvider, DDGSProvider)`. Both engines are queried in parallel and fused via Reciprocal Rank Fusion, so you keep recall even if one is throttled or briefly offline. Hits are deduplicated by URL.
- **Ranker**: `EmbeddingRanker(FastEmbedder(), min_floor=0.70)`. Passages below 0.70 cosine similarity are dropped, so a query that matches nothing returns 0 passages instead of noise. Pass `embedder=` to use your own model and `min_floor=` to tune it.
- **Cut-off**: `min_relative=0.85`. Cosine scores are bunched together, so the BM25 default of 0.4 would keep almost everything.
- **Budget**: `max_tokens=500`, `trim_relative=0.7` (keep only the sentences that answer the query).
- **Time-sensitive queries**: "latest", "recent", "2026", "release" and similar words set `freshness="year"` automatically (`auto_freshness=True`), and pages dated years ago are scored down by up to `recency_penalty=0.3`.

`AgentWebSearch(provider, ranker, ...)` called directly has the same agent defaults for budget, trimming and freshness, but a plain `recency_penalty=0.0` and BM25 unless you pass a ranker.

### Measured results

From `benchmarks/verify_v3.py`: 17 held-out queries, 231 passages graded blind (the grader did not know which config produced a passage). Every config sees the same cached search hits and pages.

| Config | tokens/query | answer rate | gibberish queries returning passages |
|---|---|---|---|
| `WebSearch`, BM25 (A) | 486 | 0.81 | 0 of 3 |
| embedding, floor 0.70 (E) | 295 | 0.81 | 0 of 3 |
| `AgentWebSearch.default()` (S) | 348 | 0.81 | 0 of 3 |

`default()` (Composite SearXNG+DDGS backend, embedding ranker) returns the same share of answered queries as plain BM25 with about 28% fewer tokens. Its nDCG@5 is lower (0.539 vs 0.589 for A), so ranking order is slightly worse on this set. The query set is small and a single person labelled the passages, so treat the numbers as indicative.

Temporal queries are the weak spot: the answer rate is 0.33 on v3 for every config (3 queries). On the v2 set, `recency_penalty=0.3` cut tokens on temporal queries from 269 to 119 per query and raised nDCG from 0.39 to 0.54, but this comes mostly from one query where old changelog pages were demoted. Pages that are recent but do not contain the answer are not helped by it.

### Tavily vs `AgentWebSearch`

[Tavily](https://tavily.com) is a hosted search API built for LLM agents. You send a query and get back ready-made text passages with a relevance score and sometimes a publication date, so there are no pages to fetch or extract. It is paid and uses an API key: `basic` depth costs 1 credit per search, `advanced` costs 2. `TavilyProvider` pins the cheapest settings (basic depth, no generated answer, no raw page content) and supports `freshness` and domain filters. The passages still go through the same `WebSearch` ranking and token budget.

From `benchmarks/compare.py`: 10 queries, scored by whether a passage contains one of the query's gold terms (not graded by hand). Hits and pages are cached, so every row sees the same data.

| | Tavily basic + BM25 | Tavily basic + own score | `AgentWebSearch` settings on SearXNG |
|---|---|---|---|
| tokens per query | 667 | 759 | 320 |
| passages per query | 3.3 | 3.8 | 5.8 |
| queries with a gold term (any) | 8/10 | 9/10 | 9/10 |
| gold term in top passage | 7/10 | 8/10 | 7/10 |
| precision (passages with a gold term) | 0.73 | 0.79 | 0.60 |
| coverage (share of gold terms found) | 0.80 | 0.78 | 0.67 |
| noise (tokens without a gold term) | 28% | 20% | 37% |
| coverage per 1k tokens | 1.20 | 1.02 | 2.08 |
| cost | 1 credit per query | 1 credit per query | free, self-hosted |

How to read it: Tavily returns cleaner passages (higher precision, less noise, a bit more coverage) but spends about twice the tokens. `AgentWebSearch` finds about as many answers for half the context, but a larger share of what it returns is off-topic. With DDGS instead of SearXNG the same settings found a gold term on 8/10 queries.

Caveats: 10 queries means one query moves a number by 0.1. This is a different, smaller test than the v3 table above, and Tavily was not run on v3 (it would need new blind labels). The Tavily rows use an 800-token budget and the `AgentWebSearch` row uses 500 (its default), so the token gap is partly a budget difference. The `AgentWebSearch` row is the `default()` settings (embedding ranker, `min_relative=0.85`, `trim_relative=0.7`) run on cached SearXNG hits; `default()` itself, with the 0.70 floor and the DDGS fallback, was not run here. Tavily advanced depth (2 credits) did not beat basic on this set (7 to 9 of 10 queries with a gold term across its variants).

## Building your own pipeline

### `WebSearch`

```python
from ideagent_search import WebSearch, SearXNGProvider, HybridRanker

async with WebSearch(
        SearXNGProvider("http://localhost:8080"),
        ranker=HybridRanker(my_embedder),  # any object with embed(list[str]) -> list[list[float]]
        max_tokens=800,
) as ws:
    result = await ws.search("fastapi websocket cancel task on disconnect")
    print(result.to_markdown())
```

`search_sync(query)` is available for non-async code. Close the pipeline with `async with` or `await ws.aclose()`: this closes the HTTP clients that ideagent_search created (a client you pass in yourself is left open).

### Combining providers

```python
from ideagent_search import (
    AgentWebSearch, CompositeProvider, DDGSProvider, FastEmbedder, HybridRanker, SearXNGProvider,
)

# Query both engines at once and fuse the rankings (Reciprocal Rank Fusion)
provider = CompositeProvider([SearXNGProvider("http://localhost:8080"), DDGSProvider()])

ws = AgentWebSearch(
    provider,
    ranker=HybridRanker(FastEmbedder(), min_floor=0.70),
    max_tokens=500,
)
```

- `SearXNGProvider(url)`: self-hosted meta-search (Google, Bing, Brave, Wikipedia). Supports freshness through `time_range`.
- `DDGSProvider()`: zero-setup DuckDuckGo search. Logs a warning when it returns only ads or nothing, which usually means it is being throttled.
- `TavilyProvider("tvly-...")`: optional paid provider that returns ready-made passages, so no pages are fetched.
- `CompositeProvider([p1, p2, ...])`: runs providers in parallel and fuses results with RRF. One failing provider does not fail the search.
- `FallbackProvider(primary, fallback, min_hits=3)`: asks `fallback` only when `primary` errors or returns fewer than `min_hits` results. On the 36 benchmark queries SearXNG always returned at least 7 hits, so the fallback only fires when SearXNG is down or errors.

### Rankers

| Ranker | Needs | Notes |
|---|---|---|
| `LexicalRanker()` | nothing | BM25, the default. Keeps exact identifiers and error codes. |
| `EmbeddingRanker(embedder, min_floor=0.0)` | an embedder | Cosine similarity. |
| `HybridRanker(embedder, alpha=0.7, min_floor=0.0)` | an embedder | Embedding blended with BM25. |

Set `min_floor` to reject non-matching text. Use 0.70 with the default `FastEmbedder` model: at 0.55 a gibberish query ("zzzxq qwpvv nonsense token") still returned 4 to 6 junk passages in our check, at 0.70 it returned none. The floor depends on the embedding model, so re-check it if you swap models. Without a floor, the hybrid ranker min-max scales scores, so the best of a set of irrelevant passages still scores 1.0 and is returned.

### Dates and freshness

- Publication dates come from HTML `<meta>` tags and JSON-LD (via trafilatura), are cross-checked with dates in the URL (`/2026/11/12/`), and are attached to `Passage.published`. A URL date wins over metadata from a different year, and dates in the future are dropped.
- Pass `freshness="day" | "week" | "month" | "year"` to `search`, or use `auto_freshness=True` to set it from the query.
- `recency_penalty` (0 to 1) only applies to time-sensitive queries: a dated page keeps its score at one year old and falls linearly to `(1 - recency_penalty)` times its score at five years. Undated pages are not penalised.

### Trimming

`trim_relative=0.7` cuts each candidate chunk down to the sentences scoring at least 70% of the chunk's score range. Use `trim_context=1` to keep neighbouring sentences and `trim_top_k` to limit trimming to the best candidates.

## Reuse in RAG

`chunk_text`, `extract_page`, `HybridRanker` / `EmbeddingRanker`, `pack` and `estimate_tokens` are public and independent of web search.

## Safety

- Only http(s) URLs are fetched. Private, loopback and link-local addresses are blocked (SSRF) on the first request and on every redirect hop.
- The address that passed the check is the address that is connected to (the host name is kept for the `Host` header and TLS), so a DNS answer that changes between the check and the connection cannot reach an internal address. If a host has several addresses, the next one is tried when a connection fails.
- Content type is checked and download size is capped.
- Page text is untrusted: treat returned passages as data, not as instructions.

## SearXNG

Enable JSON output in `settings.yml`:

    search:
      formats: [html, json]

## Benchmarks

Scripts live in `benchmarks/` and cache search hits and pages under `/private/tmp`, so re-runs are offline. Labels are in `benchmarks/labelled/`.

    python benchmarks/verify_v3.py collect   # live search once, writes the blind labelling sheet
    python benchmarks/verify_v3.py score     # scores every config against v3_labels.json
    python benchmarks/verify_v2.py score     # earlier set, includes the recency_penalty configs
    python benchmarks/live_check.py searxng  # smoke test against a real backend (or: ddgs, tavily)

`assessment.py` and `compare.py` read `TAVILY_API_KEY` from the environment or `.env` when Tavily is involved.

## Dev

    pip install -e ".[dev,embed,ddgs]" && pytest
