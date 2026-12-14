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
- **Pages**: each engine is asked for `max_results=5` hits, so up to 10 distinct pages after deduplication. Up to `fetch_top=10` of them are read in full, chunked and ranked against the query.
- **Ranker**: `EmbeddingRanker(FastEmbedder())` orders the passages by cosine similarity. Pass `embedder=` to use your own model.
- **Reranker**: a cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, ~90 MB, downloaded on first use) reads the query and each of the 40 best passages together, orders them, and drops those scoring below `rerank_min_score=-2.0`. Cosine scores are bunched together, so on their own they cannot tell an answer from a merely on-topic passage; the cross-encoder can, at ~30 ms per passage on CPU. A query that matches nothing returns 0 passages instead of noise. Pass `reranker=` to use your own, or set `rerank_model` to `null` (see [Configuration](#configuration)) to turn it off: the cosine gates `min_floor=0.70` and `min_relative=0.85` then decide what is dropped.
- **Budget**: `max_tokens=500`, `trim_relative=0.7` (keep only the sentences that answer the query).
- **Time-sensitive queries**: "latest", "recent", "2026", "release" and similar words set `freshness="year"` automatically (`auto_freshness=True`), and pages dated years ago are scored down by up to `recency_penalty=0.3`.

`AgentWebSearch(provider, ranker, ...)` called directly takes the same values from the config (budget, trimming, freshness, `recency_penalty=0.3`). It uses BM25 unless you pass a ranker, and picks the cut-off from the ranker type: `min_relative=0.85` for `EmbeddingRanker` / `HybridRanker`, 0.5 otherwise. The embedding rankers carry their own `min_floor`, 0.70 by default. It has no reranker unless you pass `reranker=` (e.g. `reranker_from_config(config.rerank)`).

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
    ranker=HybridRanker(
        my_embedder
    ),  # any object with embed(list[str]) -> list[list[float]]
    max_tokens=800,
) as ws:
    result = await ws.search("fastapi websocket cancel task on disconnect")
    print(result.to_markdown())
```

`search_sync(query)` is available for non-async code. Close the pipeline with `async with` or `await ws.aclose()`: this closes the HTTP clients that ideagent_search created (a client you pass in yourself is left open).

### Combining providers

```python
from ideagent_search import (
    AgentWebSearch,
    CompositeProvider,
    DDGSProvider,
    FastEmbedder,
    HybridRanker,
    SearXNGProvider,
)

# Query both engines at once and fuse the rankings (Reciprocal Rank Fusion)
provider = CompositeProvider([SearXNGProvider("http://localhost:8080"), DDGSProvider()])

ws = AgentWebSearch(
    provider,
    ranker=HybridRanker(FastEmbedder(), min_floor=0.70),
    min_relative=0.85,  # cosine-based cut-off; 0.5 is a BM25 value
    max_tokens=500,
)
```

`min_floor=0.70` and `min_relative=0.85` are also the defaults for a hybrid ranker; they are spelled out here because they belong together.

- `SearXNGProvider(url)`: self-hosted meta-search (Google, Bing, Brave, Wikipedia). Supports freshness through `time_range`.
- `DDGSProvider()`: zero-setup DuckDuckGo search. Logs a warning when it returns only ads or nothing, which usually means it is being throttled.
- `TavilyProvider("tvly-...")`: optional paid provider that returns ready-made passages, so no pages are fetched.
- `CompositeProvider([p1, p2, ...])`: runs providers in parallel and fuses results with RRF. One failing provider does not fail the search.
- `FallbackProvider(primary, fallback, min_hits=3)`: asks `fallback` only when `primary` errors or returns fewer than `min_hits` results. On the 36 benchmark queries SearXNG always returned at least 7 hits, so the fallback only fires when SearXNG is down or errors.

### Rankers

| Ranker | Needs | Notes |
|---|---|---|
| `LexicalRanker()` | nothing | BM25, the default. Keeps exact identifiers and error codes. |
| `EmbeddingRanker(embedder, min_floor=0.70)` | an embedder | Cosine similarity. |
| `HybridRanker(embedder, alpha=0.7, min_floor=0.70)` | an embedder | Embedding blended with BM25. |

`min_floor` rejects non-matching text; pass `min_floor=0.0` for raw cosine scores. The default 0.70 is calibrated for the default `FastEmbedder` model: at 0.55 a gibberish query ("zzzxq qwpvv nonsense token") still returned 4 to 6 junk passages in our check, at 0.70 it returned none. The floor depends on the embedding model, so re-check it if you swap models. Without a floor, the hybrid ranker min-max scales scores, so the best of a set of irrelevant passages still scores 1.0 and is returned.

### Dates and freshness

- Publication dates come from HTML `<meta>` tags and JSON-LD (via trafilatura), are cross-checked with dates in the URL (`/2026/11/12/`), and are attached to `Passage.published`. A URL date wins over metadata from a different year, and dates in the future are dropped.
- Pass `freshness="day" | "week" | "month" | "year"` to `search`, or use `auto_freshness=True` to set it from the query.
- `recency_penalty` (0 to 1) only applies to time-sensitive queries: a dated page keeps its score at one year old and falls linearly to `(1 - recency_penalty)` times its score at five years. Undated pages are not penalised.

### Trimming

`trim_relative=0.7` (the `AgentWebSearch` default; plain `WebSearch` does not trim unless you set it) cuts each candidate chunk down to the sentences scoring at least 70% of the chunk's own score range. Use `trim_context=1` to keep neighbouring sentences and `trim_top_k` to limit trimming to the best candidates.

A chunk in which no sentence matches the query trims to nothing and is dropped. If every sentence scores the same (above zero) there is nothing to rank on, and the whole chunk is kept.

Trimming is not a junk filter: the scores are scaled within each chunk, so the best sentence of any chunk with a match is always kept. Junk is rejected by the passage-level gates (`min_floor`, `min_relative`) before trimming.

## Configuration

All `AgentWebSearch` tuning values live in one place, `ideagent_search/config.py`. `AgentWebSearch(...)`, `AgentWebSearch.default()` and `scripts/try_search.py` all read them from there. Plain `WebSearch` keeps its own, more neutral defaults (800 tokens, `min_relative=0.4`, no trimming, no freshness handling).

Precedence, highest first:

1. Keyword arguments (`load_config(max_tokens=300)`, or `AgentWebSearch(..., max_tokens=300)`).
2. The JSON file passed as `path` (only when you pass one; there is no automatic file lookup or environment variable).
3. The constants in `config.py`.

| Key | Type | Default | Range | What it does | Applies to |
|---|---|---|---|---|---|
| `max_tokens` | int | 500 | > 0 | Token budget for the returned passages. | all |
| `fetch_top` | int | 10 | > 0 | Pages read in full, chunked and ranked. Up to twice as many hits are requested and fetched, so pages that refuse bots can be replaced; every page that loads is ranked, so more than `fetch_top` can be read. | all |
| `max_results` | int | 5 | > 0 | Hits asked from each search engine; the composite merges them. | `default()` / `from_config()` with the composite backend |
| `auto_freshness` | bool | true | | Sets `freshness="year"` on time-sensitive queries ("latest", "release", "2026", ...). | all |
| `trim_relative` | float or null | 0.7 | 0 to 1 | Keeps the sentences of a chunk scoring at least this share of the chunk's own score range. `null` keeps whole chunks. | all |
| `trim_context` | int | 0 | >= 0 | Also keeps this many neighbouring sentences around each kept one. | all |
| `min_relative_lexical` | float | 0.5 | 0 to 1 | Drops passages scoring below this share of the best passage. | `LexicalRanker` and custom rankers |
| `min_relative_embedding` | float | 0.85 | 0 to 1 | The same cut-off for cosine scores, which are bunched together and need a higher value. | `EmbeddingRanker`, `HybridRanker` |
| `min_floor` | float | 0.70 | 0 to 1 | Absolute cosine similarity a passage must reach; below it a passage counts as no match. | embedding rankers built from the config |
| `embedding_model` | string | `BAAI/bge-small-en-v1.5` | | fastembed model used by `default()` and the CLI. | embedding rankers built from the config |
| `recency_penalty` | float | 0.3 | 0 to 1 | On time-sensitive queries, pages five years old keep `1 - recency_penalty` of their score. | all |
| `rerank_model` | string or null | `Xenova/ms-marco-MiniLM-L-6-v2` | | fastembed cross-encoder that re-scores the best passages. `null` turns re-ranking off. When on, it replaces `min_floor` and `min_relative_*` for passages. | `default()` / `from_config()` and the CLI with `--embed` |
| `rerank_top_k` | int | 40 | > 0 | Passages, best by cosine, that the cross-encoder re-scores (~30 ms each on CPU). | as `rerank_model` |
| `rerank_min_score` | float | -2.0 | any | Cross-encoder logit below which a passage is dropped. Calibrated for the default model; returned scores are `sigmoid(logit)`, between 0 and 1. | as `rerank_model` |

Values are checked when loaded. An unknown key, a wrong type or an out-of-range value raises `ValueError` naming the key; nothing is silently replaced by a default.

> **`min_floor` depends on the embedding model.** 0.70 is calibrated for `BAAI/bge-small-en-v1.5`. Other models put unrelated text at different cosine levels, so a changed `embedding_model` needs a re-tuned floor. `load_config` raises an error if you change the model without setting `min_floor` too.

`min_floor` lives on the ranker. If you build an `EmbeddingRanker` / `HybridRanker` yourself, pass `min_floor=config.rank.min_floor` (or your own value); its default is the 0.70 constant, not the value from your JSON file.

`examples/ideagent_search.json` lists every key at its default, as a starting point:

```json
{
  "max_tokens": 500,
  "fetch_top": 10,
  "max_results": 5,
  "auto_freshness": true,
  "trim_relative": 0.7,
  "trim_context": 0,
  "min_relative_lexical": 0.5,
  "min_relative_embedding": 0.85,
  "min_floor": 0.7,
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "recency_penalty": 0.3,
  "rerank_model": "Xenova/ms-marco-MiniLM-L-6-v2",
  "rerank_top_k": 40,
  "rerank_min_score": -2.0
}
```

A file only needs the keys you change.

```python
from ideagent_search import AgentWebSearch, load_config

# default() (SearXNG + DDGS, embedding ranker) with values from a file
ws = AgentWebSearch.from_config("ideagent_search.json")

# or load and adjust, then pass the config
config = load_config("ideagent_search.json", max_tokens=800)
ws = AgentWebSearch.default(config=config)
ws = AgentWebSearch(my_provider, config=config)  # BM25, so min_relative_lexical applies
```

From the command line:

    python scripts/try_search.py "latest python version" --embed --config examples/ideagent_search.json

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

## Changelog

### Unreleased

- Pages are no longer cut off at the first `fetch_top` that load: every fetched page (up to `2 x fetch_top`) is chunked and ranked, so a relevant page late in the list is not replaced by an irrelevant one that loaded earlier. Searches embed more chunks.
- `EmbeddingRanker` and `HybridRanker` gain `without_floor()`. Search snippets are ordered with raw cosine scores, so snippets under `min_floor` keep their relative order instead of all tying at 0.
- **Changed default**: `AgentWebSearch.default()`, `from_config()` and `scripts/try_search.py --embed` re-rank the 40 best passages with a cross-encoder (`Reranker`, `CrossEncoderScorer`, new `rerank.py`), which replaces `min_floor` / `min_relative` for passages. Passage scores are now `sigmoid(logit)` instead of cosine. New config keys `rerank_model` (`null` = off, previous behaviour), `rerank_top_k`, `rerank_min_score`; new `WebSearch(..., reranker=...)` and `default(reranker=...)`. Adds ~1.3 s and a ~90 MB model download. Plain `WebSearch` / `AgentWebSearch(...)` are unchanged.
- The `embed` extra now needs `fastembed>=0.4` (first version with `TextCrossEncoder`).

### 0.3.0

- New config keys `fetch_top` (default 10) and `max_results` (default 5, hits per search engine). New `CompositeProvider(..., per_provider=N)` to cap the hits asked from each provider.
- **Changed defaults** for `AgentWebSearch` (`default()`, `from_config()` and direct construction): pages read in full go from 3 to 10, and hits requested go from 8 to `2 x fetch_top` = 20. With the composite backend each engine now returns 5 hits, so up to 10 distinct pages. Searches read more pages, so they are slower and use more fetches; set `fetch_top` lower to go back.
- Unchanged: plain `WebSearch` defaults, and `max_tokens=500`.

### 0.2.0

- New: `ideagent_search.config` with `SearchConfig` and `load_config(path=None, **overrides)`, `AgentWebSearch(..., config=...)`, `AgentWebSearch.from_config(path)`, `examples/ideagent_search.json`, and `--config` in `scripts/try_search.py`.
- **Breaking** for code that builds these classes directly:
  - `EmbeddingRanker` and `HybridRanker` default to `min_floor=0.70` (was 0.0). Pass `min_floor=0.0` for raw cosine scores.
  - `AgentWebSearch(provider, EmbeddingRanker(...) or HybridRanker(...))` uses `min_relative=0.85` (was 0.5).
  - `AgentWebSearch(...)` uses `recency_penalty=0.3` (was 0.0), like `default()`.
  - `AgentWebSearch.default()` no longer takes `min_floor`, `min_relative` or `recency_penalty` as its own arguments; pass `config=load_config(...)`. `min_relative` and `recency_penalty` still work as keyword overrides.
  - When trimming, a chunk with no matching sentence is dropped instead of being returned whole (`select_units` returns `""`).
- Unchanged: plain `WebSearch` defaults, and the values `AgentWebSearch.default()` uses when called with no arguments (only the dropped no-match chunks above differ).
