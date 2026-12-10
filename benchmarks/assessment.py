"""Quality and Efficiency Assessment: Bad vs Good Queries.

Tests:
1. Non-Tavily providers: SearXNG, DDGS (BM25 default and Embedding+Trim).
2. Tavily provider: Tavily basic (single comparison run).
3. Metrics:
   - Token consumption (tokens returned, efficiency)
   - Precision / Signal-to-noise (relevance, presence of expected key concepts)
   - Chronological correctness (presence of publication dates, recency of information)
   - Robustness on Bad Queries (nonsense handling, conversational fluff, typos, ambiguity)
"""

import asyncio
import json
import pathlib
import sys
import time
from typing import Any

from envkey import read_env_key

from ideagent_search import (
    AgentWebSearch,
    DDGSProvider,
    EmbeddingRanker,
    FastEmbedder,
    Fetcher,
    LexicalRanker,
    SearXNGProvider,
    TavilyProvider,
    WebSearch,
)

CACHE_FILE = pathlib.Path("/private/tmp/assessment_cache.json")
EMBED_CACHE_FILE = pathlib.Path("/private/tmp/assessment_embed.json")
cache = (
    json.loads(CACHE_FILE.read_text())
    if CACHE_FILE.exists()
    else {"pages": {}, "hits": {}}
)
fetcher = Fetcher()


class MemoEmbedder:
    def __init__(self):
        self._inner: FastEmbedder | None = None
        self._vecs: dict[str, list[float]] = (
            json.loads(EMBED_CACHE_FILE.read_text())
            if EMBED_CACHE_FILE.exists()
            else {}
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

    def save(self):
        EMBED_CACHE_FILE.write_text(json.dumps(self._vecs))


async def cached_fetch(urls: list[str]) -> dict[str, str | None]:
    missing = [u for u in urls if u not in cache["pages"]]
    if missing:
        got = await fetcher.fetch_many(missing)
        cache["pages"].update({u: got.get(u) for u in missing})
        CACHE_FILE.write_text(json.dumps(cache))
    return {u: cache["pages"][u] for u in urls}


# Test query battery
TEST_CASES = [
    # --- GOOD QUERIES (Specific, unambiguous, clear intent) ---
    {
        "id": "good_wal",
        "category": "good_exact",
        "query": "sqlite enable WAL mode journal_mode",
        "expected_terms": ["journal_mode", "wal"],
        "negative_terms": [],
        "temporal": False,
    },
    {
        "id": "good_ws",
        "category": "good_exact",
        "query": "cancel asyncio task when fastapi websocket disconnects",
        "expected_terms": ["websocketdisconnect", "cancel"],
        "negative_terms": [],
        "temporal": False,
    },
    {
        "id": "good_timeout",
        "category": "good_exact",
        "query": "python httpx timeout configuration connect read",
        "expected_terms": ["timeout", "connect", "read"],
        "negative_terms": [],
        "temporal": False,
    },
    {
        "id": "good_postgres_idx",
        "category": "good_exact",
        "query": "postgres CREATE INDEX CONCURRENTLY",
        "expected_terms": ["concurrently", "create index"],
        "negative_terms": [],
        "temporal": False,
    },
    # --- BAD QUERIES (Vague, ambiguous, conversational fluff, typos) ---
    {
        "id": "bad_vague_rag",
        "category": "bad_vague",
        "query": "how to reduce llm token usage in rag pipelines",
        "expected_terms": ["chunk", "token"],
        "negative_terms": [],
        "temporal": False,
    },
    {
        "id": "bad_ambiguous",
        "category": "bad_ambiguous",
        "query": "python async session",
        # Highly underspecified: could mean SQLAlchemy AsyncSession, aiohttp ClientSession, etc.
        "expected_terms": ["session"],
        "negative_terms": [],
        "temporal": False,
    },
    {
        "id": "bad_conversational_fluff",
        "category": "bad_conversational",
        "query": "can you please explain the best ways to stop an llm from hallucinating when using retrieval",
        "expected_terms": ["hallucinat", "ground"],
        "negative_terms": [],
        "temporal": False,
    },
    {
        "id": "bad_typo",
        "category": "bad_typo",
        "query": "fastapi cancel task disconect webscoket",
        "expected_terms": ["websocket", "cancel"],
        "negative_terms": [],
        "temporal": False,
    },
    # --- TEMPORAL / CHRONOLOGICAL QUERIES ---
    {
        "id": "temporal_pg_release",
        "category": "temporal",
        "query": "latest stable release of postgresql",
        # As of 2024-2026, PG 16 or 17 is current. Versions 11/12/13 are stale.
        "expected_terms": ["postgresql", "16", "17"],
        "stale_markers": ["postgresql 11", "postgresql 12", "postgresql 13"],
        "temporal": True,
    },
    {
        "id": "temporal_py313",
        "category": "temporal",
        "query": "python 3.13 free-threaded build how to enable",
        "expected_terms": ["free-threaded", "disable-gil"],
        "stale_markers": [],
        "temporal": True,
    },
    # --- NEGATIVE / ADVERSARIAL QUERY (Nonsense) ---
    {
        "id": "bad_gibberish",
        "category": "bad_nonsense",
        "query": "grxplt vombaq yidwuk zeqfnj",
        "expected_terms": [],
        "negative_terms": [],
        "temporal": False,
        "expect_empty": True,
    },
]


async def evaluate_pipeline(name: str, ws: WebSearch) -> dict[str, Any]:
    print("\n==========================================")
    print(f"RUNNING CONFIG: {name}")
    print("==========================================")
    results = []
    total_tokens = 0
    total_passages = 0
    total_latency = 0.0

    for tc in TEST_CASES:
        q = tc["query"]
        t0 = time.perf_counter()
        resp = await ws.search(q)
        dt = time.perf_counter() - t0
        total_latency += dt

        tok = resp.tokens
        num_p = len(resp.passages)
        total_tokens += tok
        total_passages += num_p

        # Text analysis
        joined_text = " ".join(p.text for p in resp.passages).lower()
        dates = [p.published for p in resp.passages if p.published]

        # Precision & signal
        exp_found = [
            term for term in tc["expected_terms"] if term.lower() in joined_text
        ]
        exp_cov = (
            len(exp_found) / max(len(tc["expected_terms"]), 1)
            if tc["expected_terms"]
            else (1.0 if num_p == 0 else 0.0)
        )

        # Check for stale markers on temporal queries
        stale_found = [
            s for s in tc.get("stale_markers", []) if s.lower() in joined_text
        ]

        # Gibberish check: should produce 0 passages and 0 tokens
        is_empty = num_p == 0
        gibberish_handled_correctly = is_empty if tc.get("expect_empty") else True

        # Top passage relevance
        top_passage_hit = False
        if resp.passages and tc["expected_terms"]:
            top_text = resp.passages[0].text.lower()
            top_passage_hit = any(
                term.lower() in top_text for term in tc["expected_terms"]
            )

        record = {
            "id": tc["id"],
            "category": tc["category"],
            "query": q,
            "latency_s": round(dt, 2),
            "passages": num_p,
            "tokens": tok,
            "pages_fetched": resp.pages_fetched,
            "expected_coverage": round(exp_cov, 2),
            "expected_terms_found": exp_found,
            "dates_present": len(dates),
            "sample_dates": dates[:3],
            "stale_markers_found": stale_found,
            "top1_relevant": top_passage_hit,
            "gibberish_handled": gibberish_handled_correctly,
        }
        results.append(record)

        print(
            f"[{dt:4.1f}s] {tc['id']:25} | tok={tok:4} | pass={num_p:2} | "
            f"cov={exp_cov:.2f} | dates={len(dates)}/{num_p} | top1={'YES' if top_passage_hit else ('N/A' if tc.get('expect_empty') else 'NO')}",
            flush=True,
        )
        if tc.get("expect_empty") and num_p > 0:
            print(
                f"      [WARNING: Gibberish produced {num_p} passages and {tok} tokens!]"
            )
        if stale_found:
            print(f"      [CHRONOLOGY WARNING: Stale markers found: {stale_found}]")

    summary = {
        "config": name,
        "total_tokens": total_tokens,
        "total_passages": total_passages,
        "total_latency_s": round(total_latency, 2),
        "avg_tokens_per_query": round(total_tokens / len(TEST_CASES), 1),
        "results": results,
    }
    return summary


async def main():
    include_tavily = "--with-tavily" in sys.argv
    fast_embed = MemoEmbedder()
    emb_ranker = EmbeddingRanker(fast_embed, min_floor=0.70)

    configs = {}
    target = (
        sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "all"
    )

    # 1. Non-Tavily: SearXNG default (BM25, no trim)
    if target in ("all", "searxng_default"):
        searx_default = WebSearch(
            SearXNGProvider("http://127.0.0.1:8080"),
            LexicalRanker(),
            fetch_many=cached_fetch,
        )
        configs["searxng_default_bm25"] = await evaluate_pipeline(
            "SearXNG (Default BM25)", searx_default
        )
        await searx_default.aclose()

    # 2. Non-Tavily: SearXNG with Embedding + min_relative=0.85 + trim0.7
    if target in ("all", "searxng_emb_trim"):
        searx_emb_trim = WebSearch(
            SearXNGProvider("http://127.0.0.1:8080"),
            emb_ranker,
            fetch_many=cached_fetch,
            min_relative=0.85,
            trim_relative=0.7,
        )
        configs["searxng_emb_trim"] = await evaluate_pipeline(
            "SearXNG (Embedding + Trim0.7)", searx_emb_trim
        )
        await searx_emb_trim.aclose()

    # 2b. AgentWebSearch as shipped (BM25, built-in trim/min_relative defaults)
    if target in ("all", "searxng_agent_default"):
        agent_default = AgentWebSearch(
            SearXNGProvider("http://127.0.0.1:8080"),
            fetch_many=cached_fetch,
        )
        configs["searxng_agent_default"] = await evaluate_pipeline(
            "SearXNG (AgentWebSearch default)", agent_default
        )
        await agent_default.aclose()

    # 2c. AgentWebSearch + EmbeddingRanker(min_floor=0.70)
    if target in ("all", "searxng_agent_emb"):
        agent_emb = AgentWebSearch(
            SearXNGProvider("http://127.0.0.1:8080"),
            emb_ranker,
            fetch_many=cached_fetch,
            min_relative=0.85,
            recency_penalty=0.0,
        )
        configs["searxng_agent_emb"] = await evaluate_pipeline(
            "SearXNG (AgentWebSearch + Embedding floor0.70)", agent_emb
        )
        await agent_emb.aclose()

    # 3. Non-Tavily: DDGS default (BM25, no trim)
    if target in ("all", "ddgs_default"):
        ddgs_default = WebSearch(
            DDGSProvider(), LexicalRanker(), fetch_many=cached_fetch
        )
        configs["ddgs_default_bm25"] = await evaluate_pipeline(
            "DDGS (Default BM25)", ddgs_default
        )
        await ddgs_default.aclose()

    # 4. Non-Tavily: DDGS with Embedding + min_relative=0.9 + trim0.7
    if target in ("all", "ddgs_emb_trim"):
        ddgs_emb_trim = WebSearch(
            DDGSProvider(),
            emb_ranker,
            fetch_many=cached_fetch,
            min_relative=0.9,
            trim_relative=0.7,
        )
        configs["ddgs_emb_trim"] = await evaluate_pipeline(
            "DDGS (Embedding + Trim0.7)", ddgs_emb_trim
        )
        await ddgs_emb_trim.aclose()

    # 5. Tavily comparison (if requested)
    if include_tavily:
        tavily_key = read_env_key("TAVILY_API_KEY")
        if tavily_key:
            tavily_provider = TavilyProvider(tavily_key)
            tavily_ws = WebSearch(tavily_provider, LexicalRanker())
            configs["tavily_basic_bm25"] = await evaluate_pipeline(
                "Tavily (Basic BM25)", tavily_ws
            )
            await tavily_ws.aclose()
        else:
            print("[WARN] TAVILY_API_KEY not found; skipping Tavily comparison.")

    # Save complete evaluation output
    fast_embed.save()
    out_file = "/private/tmp/assessment_results.json"
    existing = (
        json.loads(pathlib.Path(out_file).read_text())
        if pathlib.Path(out_file).exists()
        else {}
    )
    existing.update(configs)
    pathlib.Path(out_file).write_text(json.dumps(existing, indent=2))
    print(f"\nAssessment completed! Results saved to {out_file}")


if __name__ == "__main__":
    asyncio.run(main())
