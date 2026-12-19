"""search -> pick pages -> fetch -> clean -> chunk -> rank -> pack to budget."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

from .budget import estimate_tokens, pack
from .chunk import chunk_text
from .compress import select_units, split_units
from .config import DEFAULT_CONFIG, SearchConfig, load_config
from .dates import recency_factor, resolve_published
from .embed import FastEmbedder
from .extract import extract_page
from .fetch import Fetcher
from .models import Passage, SearchHit, SearchResponse
from .providers import (
    CompositeProvider,
    DDGSProvider,
    FallbackProvider,
    SearXNGProvider,
)
from .providers.base import SearchProvider, aclose_providers
from .rank import Embedder, EmbeddingRanker, HybridRanker, LexicalRanker, Ranker
from .rerank import Reranker, reranker_from_config

FetchMany = Callable[[list[str]], Awaitable[dict[str, str | None]]]

DEFAULT_SEARXNG_URL = "http://localhost:8080"


_TEMPORAL_KEYWORDS = frozenset(
    [
        "latest",
        "recent",
        "newest",
        "current",
        "release",
        "releases",
        "changelog",
        "roadmap",
        "update",
        "updates",
        "version",
    ]
)


def _detect_temporal_intent(query: str) -> bool:
    q_lower = query.lower()
    words = set(re.findall(r"\b\w+\b", q_lower))
    if words & _TEMPORAL_KEYWORDS or "what's new" in q_lower or "whats new" in q_lower:
        return True
    return bool(re.search(r"\b202[0-9]\b", q_lower))


def _supports_freshness(provider: SearchProvider) -> bool:
    try:
        sig = inspect.signature(provider.search)
        return "freshness" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):  # no introspectable signature
        return False


def _blend_with_engine_order(snippet_order: list[int], k: int = 10) -> list[int]:
    """Reciprocal-rank fusion of our snippet ranking with the search engine's own order.

    `snippet_order` lists hit indexes best first; a hit's index is its engine position.
    Snippets are only ~150 characters, so on their own they pick the wrong pages to fetch.
    """
    snippet_rank = {hit: rank for rank, hit in enumerate(snippet_order)}
    return sorted(
        snippet_order, key=lambda hit: -(1 / (k + hit) + 1 / (k + snippet_rank[hit]))
    )


class WebSearch:
    def __init__(
        self,
        provider: SearchProvider,
        ranker: Ranker | None = None,
        *,
        fetcher: Fetcher | None = None,
        fetch_many: FetchMany | None = None,  # injectable for tests / custom fetching
        max_hits: int = 8,
        fetch_top: int = 3,
        max_tokens: int = 800,
        passages_per_url: int = 2,
        chunk_chars: int = 600,
        min_score: float | None = None,
        min_relative: float | None = 0.4,
        trim_relative: float | None = None,
        trim_context: int = 0,
        trim_top_k: int | None = None,
        auto_freshness: bool = False,
        recency_penalty: float = 0.0,
        reranker: Reranker | None = None,
        prefilter_keep: int | None = None,
    ):
        self.provider = provider
        self.ranker = ranker or LexicalRanker()
        # Snippets are only ordered, never dropped, so they need the raw scores: with the floor,
        # every snippet under it scores 0 and their order falls back to engine order alone.
        # The same holds for passages headed to the reranker, which decides what is dropped.
        without_floor = getattr(self.ranker, "without_floor", None)
        self._raw_ranker = without_floor() if without_floor else self.ranker
        # When set, a cross-encoder orders the best passages and drops the irrelevant ones,
        # replacing min_score / min_relative (and the ranker's floor) for passages.
        self.reranker = reranker
        self._fetcher = fetcher
        self._fetch_many = fetch_many
        self.max_hits, self.fetch_top = max_hits, fetch_top
        self.max_tokens, self.passages_per_url = max_tokens, passages_per_url
        self.chunk_chars, self.min_score = chunk_chars, min_score
        # Fraction of the best score a passage must reach. The default 0.4 is tuned for
        # BM25; cosine scores (EmbeddingRanker) are bunched together, so it needs ~0.85+ there.
        self.min_relative = min_relative
        # Keep only the sentences of a chunk scoring at least this fraction of the chunk's own
        # score range (None = keep whole chunks). `trim_context` keeps neighbours of kept sentences.
        self.trim_relative, self.trim_context = trim_relative, trim_context
        self.trim_top_k = trim_top_k
        self.auto_freshness = auto_freshness
        # On time-sensitive queries, scores of dated pages fall linearly from 1x at one year
        # old to (1 - recency_penalty)x at five years. 0 disables it; undated pages are kept.
        self.recency_penalty = recency_penalty
        # With a reranker, only its top_k passages can survive, so chunks outside the
        # BM25 top `prefilter_keep` (default 2x top_k) are dropped before embedding.
        self._prefilter_keep = prefilter_keep

    async def _trim(self, query: str, candidates: list[Passage]) -> None:
        """Cut each chunk down to its query-relevant sentences, so the budget buys more distinct answers."""
        units = [split_units(c.text) for c in candidates]
        scores = await self._rank(query, [u for chunk in units for u in chunk])
        start = 0
        for c, chunk in zip(candidates, units):
            end = start + len(chunk)
            c.text = select_units(
                chunk, scores[start:end], self.trim_relative, self.trim_context
            )
            c.tokens = estimate_tokens(c.text)
            start = end

    async def _fetch(self, urls: list[str]) -> dict[str, str | None]:
        if self._fetch_many:
            return await self._fetch_many(urls)
        if self._fetcher is None:
            self._fetcher = Fetcher()
        failures_before = dict(self._fetcher.failures)
        res = await self._fetcher.fetch_many(urls)
        failures_after = dict(self._fetcher.failures)
        new_failures = {
            k: failures_after[k] - failures_before.get(k, 0)
            for k in failures_after
            if failures_after[k] > failures_before.get(k, 0)
        }
        if new_failures:
            logger.debug("Fetch failures breakdown for %d URLs: %s", len(urls), new_failures)
        return res

    async def _rank(
        self, query: str, texts: list[str], ranker: Ranker | None = None
    ) -> list[float]:
        # embedders are usually sync/CPU-bound: keep the event loop free
        return await asyncio.to_thread((ranker or self.ranker).rank, query, texts)

    def _score_gates(self, candidates: list[Passage]) -> list[Passage]:
        """Without a reranker: drop passages by the ranker's own scores (min_score, min_relative)."""
        if not self.provider.returns_passages and max(c.score for c in candidates) <= 0:
            # Nothing matches the query: better to return nothing than noise. Providers that
            # already select passages by relevance (Tavily) are trusted, so this does not apply.
            logger.info("All passage scores <= 0: returning empty response")
            return []

        if self.min_score is not None:
            before_cnt = len(candidates)
            candidates = [c for c in candidates if c.score >= self.min_score]
            logger.debug(
                "min_score filter (score >= %.4f): kept %d/%d passages",
                self.min_score,
                len(candidates),
                before_cnt,
            )

        if self.min_relative is not None and candidates:
            cutoff = self.min_relative * max(c.score for c in candidates)
            before_cnt = len(candidates)
            candidates = [c for c in candidates if c.score >= cutoff]
            logger.debug(
                "min_relative filter (cutoff = %.4f): kept %d/%d passages",
                cutoff,
                len(candidates),
                before_cnt,
            )
        return candidates

    async def aclose(self) -> None:
        """Releases the page fetcher and any HTTP client the provider created itself."""
        if self._fetcher:
            await self._fetcher.aclose()
        await aclose_providers(self.provider)

    async def __aenter__(self) -> WebSearch:  # noqa: PYI034  # typing.Self needs Python 3.11
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def search(
        self, query: str, *, max_tokens: int | None = None, freshness: str | None = None
    ) -> SearchResponse:
        """`freshness` ("day", "week", "month", "year") limits results to that recent window."""
        budget = self.max_tokens if max_tokens is None else max_tokens
        temporal = _detect_temporal_intent(query)
        if freshness is None and self.auto_freshness and temporal:
            freshness = "year"
        provider_kw = {}
        if freshness and _supports_freshness(self.provider):
            provider_kw["freshness"] = freshness
        hits = await self.provider.search(query, self.max_hits, **provider_kw)
        if not hits:
            logger.info("Search '%s': provider returned 0 hits", query)
            return SearchResponse(query=query)

        logger.info("Search '%s': provider returned %d hits", query, len(hits))
        for idx, h in enumerate(hits):
            logger.debug("Hit #%d: [%s] %s (source=%s)", idx + 1, h.title, h.url, h.source or "unknown")

        candidates: list[Passage] = []
        fetched = 0

        if self.provider.returns_passages:
            to_fetch: list[SearchHit] = []
            snippet_hits = hits
        else:
            snippet_scores = await self._rank(
                query, [f"{h.title}\n{h.snippet}" for h in hits], self._raw_ranker
            )
            order = sorted(
                range(len(hits)), key=lambda i: snippet_scores[i], reverse=True
            )
            order = _blend_with_engine_order(order)
            # Try twice as many pages as needed: many sites refuse bots (403), and a spare
            # page is cheap because the fetches run in parallel. Every page that loads is
            # kept: passage ranking, not the order pages happened to load in, decides.
            to_fetch = [hits[i] for i in order[: self.fetch_top * 2]]
            logger.debug(
                "Ranked %d snippets; selected top %d URLs for page fetch (target: %d): %s",
                len(hits),
                len(to_fetch),
                self.fetch_top,
                [h.url for h in to_fetch],
            )
            snippet_hits = []  # filled below with the hits whose page could not be read

        pages: dict[str, str | None] = {}
        if to_fetch:
            pages = await self._fetch([h.url for h in to_fetch])
        by_url = {h.url: h for h in hits}
        for url, html in pages.items():
            page = extract_page(html, url) if html else None
            if not page:
                logger.debug(
                    "Page extraction failed for %s -> using search snippet fallback",
                    url,
                )
                snippet_hits.append(by_url[url])
                continue
            fetched += 1
            title = page.title or by_url[url].title
            pub_date = resolve_published(page.published, by_url[url].published, url)
            chunks = chunk_text(page.text, self.chunk_chars)
            logger.debug(
                "Fetched and extracted %s (%d chars -> %d chunks)",
                url,
                len(page.text),
                len(chunks),
            )
            for c in chunks:
                candidates.append(
                    Passage(text=c, url=url, title=title, score=0.0, published=pub_date)
                )

        for h in snippet_hits:
            if h.snippet.strip():
                candidates.append(
                    Passage(
                        text=h.snippet.strip(),
                        url=h.url,
                        title=h.title,
                        score=0.0,
                        published=resolve_published(None, h.published, h.url),
                    )
                )

        logger.info(
            "Ingestion complete: %d pages fetched, %d snippet fallbacks, %d total candidate passages",
            fetched,
            len(snippet_hits),
            len(candidates),
        )

        if not candidates:
            return SearchResponse(query=query, pages_fetched=fetched)

        # Providers that already select passages by relevance (Tavily) are trusted as they are.
        reranking = self.reranker is not None and not self.provider.returns_passages
        ranker = self._raw_ranker if reranking else self.ranker
        prefilter_keep = self._prefilter_keep
        if prefilter_keep is None and reranking:
            prefilter_keep = 2 * self.reranker.top_k
        if reranking and prefilter_keep and len(candidates) > prefilter_keep:
            # Embedding every chunk of every page is the pipeline's main cost, and the
            # cross-encoder only ever re-scores its own top_k anyway. A cheap BM25 pass
            # keeps the chunks that share terms with the query (2x top_k, so the cosine
            # top_k is comfortably inside); the rest are dropped before embedding and
            # can never survive the reranker's top_k cut.
            lex = LexicalRanker()
            lex_scores = lex.rank(query, [c.text for c in candidates])
            keep_idx = set(
                sorted(range(len(candidates)), key=lambda i: -lex_scores[i])[
                    :prefilter_keep
                ]
            )
            candidates = [c for i, c in enumerate(candidates) if i in keep_idx]
            logger.debug(
                "BM25 pre-filter: kept %d of %d candidate chunks for embedding (rerank top_k=%d)",
                len(candidates),
                len(lex_scores),
                self.reranker.top_k,
            )
        scores = await self._rank(query, [c.text for c in candidates], ranker)
        for c, s in zip(candidates, scores):
            c.score = float(s)
            c.tokens = estimate_tokens(c.text)

        max_score = max((c.score for c in candidates), default=0.0)
        logger.debug(
            "Passage ranking: scored %d candidates (max score: %.4f)",
            len(candidates),
            max_score,
        )

        if reranking:
            before_cnt = len(candidates)
            candidates = await asyncio.to_thread(self.reranker.rerank, query, candidates)
            logger.debug(
                "Cross-encoder: re-scored the best %d of %d passages, kept %d (logit >= %.2f)",
                min(self.reranker.top_k, before_cnt),
                before_cnt,
                len(candidates),
                self.reranker.min_score,
            )

        if temporal:  # on "latest ..." queries a stale page is a wrong answer, not a weaker one
            for c in candidates:
                c.score *= recency_factor(c.published, self.recency_penalty)

        if not reranking:
            candidates = self._score_gates(candidates)

        if not candidates:
            logger.info("No passages cleared relevance thresholds")
            return SearchResponse(query=query, pages_fetched=fetched)

        if temporal:
            candidates.sort(key=lambda c: (c.score, c.published or ""), reverse=True)
        else:
            candidates.sort(key=lambda c: c.score, reverse=True)

        if self.trim_relative is not None and not self.provider.returns_passages:
            # Only trim top candidates that can fit in budget, saving CPU & tokens
            trim_limit = self.trim_top_k or max(
                10, self.fetch_top * self.passages_per_url * 2
            )
            if self.trim_top_k is None:
                # Trimming re-embeds every unit of every trimmed chunk, so do not trim
                # more chunks than could ever fit in the token budget anyway: pack() keeps
                # at most passages_per_url per URL and skips what does not fit, so the
                # top `budget // min_chunk_tokens` chunks are a generous upper bound.
                min_chunk_tokens = max(1, (self.chunk_chars // 2) // 4)
                fit = max(10, budget // min_chunk_tokens)
                trim_limit = min(trim_limit, fit)
            to_trim = candidates[:trim_limit]
            tokens_before = sum(c.tokens for c in to_trim)
            await self._trim(query, to_trim)
            # A chunk with no matching sentence trims to "": it is noise, so drop it.
            to_trim = [c for c in to_trim if c.text]
            tokens_after = sum(c.tokens for c in to_trim)
            logger.debug(
                "Unit trimming: trimmed top %d passages (%d tokens -> %d non-empty passages, %d tokens)",
                min(trim_limit, len(candidates)),
                tokens_before,
                len(to_trim),
                tokens_after,
            )
            candidates = to_trim + candidates[trim_limit:]

        chosen = pack(candidates, budget, self.passages_per_url)
        logger.info(
            "Packed %d passages into %d tokens (budget: %d)",
            len(chosen),
            sum(p.tokens for p in chosen),
            budget,
        )
        return SearchResponse(
            query=query,
            passages=chosen,
            tokens=sum(p.tokens for p in chosen),
            pages_fetched=fetched,
        )

    def search_sync(self, query: str, **kw) -> SearchResponse:
        return asyncio.run(self.search(query, **kw))


class AgentWebSearch(WebSearch):
    """WebSearch tuned specifically for autonomous LLM agents.

    Defaults to token-frugal extractive trimming (saving ~70% context tokens),
    automatic query temporal intent detection, and compact candidate budgets.
    All tuning values come from `config` (see config.py); any WebSearch keyword
    argument passed in `kw` overrides the config value.
    """

    def __init__(
        self,
        provider: SearchProvider,
        ranker: Ranker | None = None,
        *,
        config: SearchConfig = DEFAULT_CONFIG,
        **kw,
    ):
        ranker = ranker or LexicalRanker()
        settings = {
            "max_tokens": config.max_tokens,
            "fetch_top": config.fetch_top,
            # Twice fetch_top, so pages refused by the site (403) can be replaced.
            "max_hits": config.fetch_top * 2,
            "trim_relative": config.trim.relative,
            "trim_context": config.trim.context,
            "auto_freshness": config.auto_freshness,
            "min_relative": _min_relative_for(ranker, config),
            "recency_penalty": config.rank.recency_penalty,
        }
        super().__init__(provider=provider, ranker=ranker, **{**settings, **kw})
        self.config = config

    @classmethod
    def from_config(
        cls, path: str, searxng_url: str = DEFAULT_SEARXNG_URL, **kw
    ) -> AgentWebSearch:
        """`default()` built from a JSON config file (see `load_config`)."""
        return cls.default(searxng_url, config=load_config(path), **kw)

    @classmethod
    def default(
        cls,
        searxng_url: str = DEFAULT_SEARXNG_URL,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        config: SearchConfig = DEFAULT_CONFIG,
        backend: str = "composite",
        **kw,
    ) -> AgentWebSearch:
        """Factory for a high-quality, token-frugal AgentWebSearch.

        By default this uses CompositeProvider(SearXNG + DDGS) so both engines are queried in
        parallel and fused via Reciprocal Rank Fusion. To keep the old behaviour where DDGS is
        only queried when SearXNG is down or returns too few hits, pass ``backend="fallback"``.

        Passages are ranked by cosine similarity; a cross-encoder (`config.rerank.model`)
        then re-scores the best `config.rerank.top_k` and drops those below
        `config.rerank.min_score`, so a query that matches nothing returns an empty response.
        With `rerank_model` set to null, the cosine gates (`min_floor`, `min_relative_embedding`)
        do that instead. On time-sensitive queries, pages dated years ago are scored down by up
        to `config.rank.recency_penalty`. The embedder is FastEmbedder(config.rank.embedding_model)
        and the reranker is built from `config.rerank`, unless one is passed. Needs
        `ideagent_search[embed,ddgs]`.
        """
        if backend == "composite":
            provider = CompositeProvider(
                [SearXNGProvider(searxng_url), DDGSProvider()],
                per_provider=config.max_results,
            )
        elif backend == "fallback":
            provider = FallbackProvider(SearXNGProvider(searxng_url), DDGSProvider())
        else:
            raise ValueError("backend must be 'composite' or 'fallback'")

        embedder = embedder or FastEmbedder(config.rank.embedding_model)
        ranker = EmbeddingRanker(embedder, min_floor=config.rank.min_floor)
        reranker = reranker or reranker_from_config(config.rerank)
        return cls(provider, ranker, config=config, reranker=reranker, **kw)


def _min_relative_for(ranker: Ranker, config: SearchConfig) -> float:
    """Cosine scores are bunched together, so embedding rankers need a higher cutoff."""
    if isinstance(ranker, (EmbeddingRanker, HybridRanker)):
        return config.rank.min_relative_embedding
    return config.rank.min_relative_lexical
