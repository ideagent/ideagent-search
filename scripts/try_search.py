"""Try ideagent_search from the command line.

Usage:
    python scripts/try_search.py "latest python release"
    python scripts/try_search.py "fastapi websocket disconnect" --json
    python scripts/try_search.py "query" --searxng http://localhost:8080
    python scripts/try_search.py "query" --embed
    python scripts/try_search.py "query" --embed --config examples/ideagent_search.json

Default: DuckDuckGo provider (needs internet, no server) with BM25 ranking.
--searxng uses a SearXNG instance instead; --embed uses the local embedding
ranker (downloads a model on first run). Tuning values come from the library's
config (ideagent_search.config); --config overrides them from a JSON file.
"""

import argparse
import asyncio
import json

from ideagent_search import (
    AgentWebSearch,
    DDGSProvider,
    EmbeddingRanker,
    FastEmbedder,
    LexicalRanker,
    SearXNGProvider,
    load_config,
)


def build_search(
    searxng_url: str | None, use_embed: bool, config_path: str | None = None
) -> AgentWebSearch:
    config = load_config(config_path)
    provider = SearXNGProvider(searxng_url) if searxng_url else DDGSProvider()
    if not use_embed:
        return AgentWebSearch(provider, LexicalRanker(), config=config)
    embedder = FastEmbedder(config.rank.embedding_model)
    ranker = EmbeddingRanker(embedder, min_floor=config.rank.min_floor)
    return AgentWebSearch(provider, ranker, config=config)


async def run(
    query: str,
    searxng_url: str | None,
    use_embed: bool,
    as_json: bool,
    config_path: str | None,
) -> None:
    async with build_search(searxng_url, use_embed, config_path) as ws:
        result = await ws.search(query)
    if as_json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(result.to_markdown())


def main() -> None:
    parser = argparse.ArgumentParser(description="Query ideagent_search.")
    parser.add_argument("query", help="search query")
    parser.add_argument("--searxng", metavar="URL", help="use a SearXNG instance")
    parser.add_argument("--embed", action="store_true", help="use the embedding ranker")
    parser.add_argument(
        "--json", action="store_true", help="print JSON instead of markdown"
    )
    parser.add_argument(
        "--config", metavar="PATH", help="JSON file overriding tuning defaults"
    )
    args = parser.parse_args()
    asyncio.run(run(args.query, args.searxng, args.embed, args.json, args.config))


if __name__ == "__main__":
    main()
