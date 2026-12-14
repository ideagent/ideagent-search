"""Cross-encoder re-ranking of the best passages.

Cosine scores from an embedding model sit in a narrow band, so a relevant passage and a
merely on-topic one often score the same. A cross-encoder reads the query and the passage
together and separates them much better, at ~30 ms per passage on CPU. It therefore only
re-scores the `top_k` best passages by cosine.

`PairScorer` is a tiny protocol so callers (and tests) can pass their own model:
    class MyScorer:
        def score(self, query: str, texts: list[str]) -> list[float]: ...
"""

from __future__ import annotations

import math
from typing import Protocol

from .config import (
    DEFAULT_RERANK_MIN_SCORE,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RERANK_TOP_K,
    RerankConfig,
)
from .models import Passage

try:
    from fastembed.rerank.cross_encoder import TextCrossEncoder
except ImportError:  # optional dependency, reported when CrossEncoderScorer is built
    TextCrossEncoder = None


class PairScorer(Protocol):
    # Unbounded relevance logits: > 0 likely answers the query, < 0 likely does not.
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderScorer:
    """Satisfies `PairScorer` with a fastembed cross-encoder. The model downloads on first use."""

    def __init__(self, model: str = DEFAULT_RERANK_MODEL):
        if TextCrossEncoder is None:
            raise ImportError(
                "CrossEncoderScorer needs fastembed: pip install 'ideagent_search[embed]'"
            )
        self._model = TextCrossEncoder(model_name=model)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, texts)]


class Reranker:
    """Re-scores the `top_k` best passages with a `PairScorer` and drops the irrelevant ones.

    Passages whose logit is below `min_score` are dropped; the others get sigmoid(logit) as
    their score, so scores stay between 0 and 1 like cosine scores.
    """

    def __init__(
        self,
        scorer: PairScorer,
        top_k: int = DEFAULT_RERANK_TOP_K,
        min_score: float = DEFAULT_RERANK_MIN_SCORE,
    ):
        self.scorer = scorer
        self.top_k, self.min_score = top_k, min_score

    def rerank(self, query: str, passages: list[Passage]) -> list[Passage]:
        best = sorted(passages, key=lambda p: p.score, reverse=True)[: self.top_k]
        if not best:
            return []
        logits = self.scorer.score(query, [p.text for p in best])
        kept = []
        for p, logit in zip(best, logits):
            if logit >= self.min_score:
                p.score = 1 / (1 + math.exp(-logit))
                kept.append(p)
        return kept


def reranker_from_config(config: RerankConfig) -> Reranker | None:
    """The cross-encoder Reranker described by `config`, or None when re-ranking is off."""
    if config.model is None:
        return None
    return Reranker(CrossEncoderScorer(config.model), config.top_k, config.min_score)
