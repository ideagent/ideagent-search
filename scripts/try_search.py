"""Try ideagent_search from the command line.

Usage:
    python scripts/try_search.py "latest python release"
    python scripts/try_search.py "fastapi websocket disconnect" --json
    python scripts/try_search.py "query" --searxng http://localhost:8080
    python scripts/try_search.py "query" --embed
    python scripts/try_search.py "query" --embed --config examples/ideagent_search.json

Default: DuckDuckGo provider (needs internet, no server) with BM25 ranking.
--searxng uses a SearXNG instance instead; --embed uses the local embedding
ranker plus the cross-encoder reranker from the config (downloads both models on
first run; set "rerank_model": null in a --config file to skip the reranker). Tuning values come from the library's
config (ideagent_search.config); --config overrides them from a JSON file.
"""

import argparse
import asyncio
import json
import logging

from ideagent_search import (
    AgentWebSearch,
    CompositeProvider,
    DDGSProvider,
    EmbeddingRanker,
    FastEmbedder,
    LexicalRanker,
    SearXNGProvider,
    load_config,
    reranker_from_config,
)


def build_search(
    searxng_url: str | None,
    use_embed: bool,
    config_path: str | None = None,
    use_composite: bool = False,
) -> AgentWebSearch:
    config = load_config(config_path)
    if use_composite:
        sx = SearXNGProvider(searxng_url) if searxng_url else SearXNGProvider()
        provider = CompositeProvider([sx, DDGSProvider()])
    elif searxng_url:
        provider = SearXNGProvider(searxng_url)
    else:
        provider = DDGSProvider()
    if not use_embed:
        return AgentWebSearch(provider, LexicalRanker(), config=config)
    embedder = FastEmbedder(config.rank.embedding_model)
    ranker = EmbeddingRanker(embedder, min_floor=config.rank.min_floor)
    reranker = reranker_from_config(config.rerank)
    return AgentWebSearch(provider, ranker, config=config, reranker=reranker)


async def run(
    query: str,
    searxng_url: str | None,
    use_embed: bool,
    as_json: bool,
    config_path: str | None,
    use_composite: bool = False,
) -> None:
    async with build_search(searxng_url, use_embed, config_path, use_composite) as ws:
        result = await ws.search(query)
    if as_json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(result.to_markdown())


def main() -> None:
    parser = argparse.ArgumentParser(description="Query ideagent_search.")
    parser.add_argument("query", help="search query")
    parser.add_argument("--searxng", metavar="URL", help="use a SearXNG instance")
    parser.add_argument(
        "--composite",
        action="store_true",
        help="use CompositeProvider (SearXNG + DDGS)",
    )
    parser.add_argument("--embed", action="store_true", help="use the embedding ranker")
    parser.add_argument(
        "--json", action="store_true", help="print JSON instead of markdown"
    )
    parser.add_argument(
        "--config", metavar="PATH", help="JSON file overriding tuning defaults"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase verbosity (-v for INFO, -vv for DEBUG)",
    )
    args = parser.parse_args()

    if args.verbose >= 2:
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    elif args.verbose == 1:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
    else:
        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )

    kwargs = {}
    if args.composite:
        kwargs["use_composite"] = True
    asyncio.run(
        run(
            args.query,
            args.searxng,
            args.embed,
            args.json,
            args.config,
            **kwargs,
        )
    )


if __name__ == "__main__":
    main()
