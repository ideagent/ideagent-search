"""Rankers score candidate texts against a query. Higher is better.

`Embedder` is a tiny protocol so the RAG server can pass its own model:
    class MyEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]: ...
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

import numpy as np

from .config import DEFAULT_MIN_FLOOR_EMBEDDING

_TOKEN = re.compile(r"[A-Za-z0-9_]+")


_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    ]
)


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for t in _TOKEN.findall(text):
        out.append(t.lower())
        if "_" in t:  # snake_case identifiers also match their parts
            out.extend(p.lower() for p in t.split("_") if p)
    return out


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class Ranker(Protocol):
    # Scores must be >= 0 and 0 must mean "no match": the pipeline returns nothing when
    # every candidate scores 0, and min_relative is a fraction of the best score.
    def rank(self, query: str, texts: list[str]) -> list[float]: ...


class LexicalRanker:
    """BM25 over the candidate set. No model, no dependencies."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def rank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        docs = [_tokens(t) for t in texts]
        q = set(_tokens(query))
        # Filler words ("what is the ...") would otherwise let short snippets outscore real
        # answers; keep them only if the query has nothing else.
        q = (q - _STOPWORDS) or q
        n = len(docs)
        avg = (sum(len(d) for d in docs) / n) or 1.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d) & q)
        scores: list[float] = []
        for d in docs:
            tf = Counter(d)
            s = 0.0
            for term in q:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                f = tf[term]
                s += (
                    idf
                    * f
                    * (self.k1 + 1)
                    / (f + self.k1 * (1 - self.b + self.b * len(d) / avg))
                )
            scores.append(s)
        return scores


def _minmax(xs: list[float]) -> list[float]:
    lo, hi = min(xs), max(xs)
    if hi - lo < 1e-12:
        # No spread: keep "has signal" (1.0) apart from "no signal" (0.0).
        return [1.0 if hi > 0 else 0.0 for _ in xs]
    return [(x - lo) / (hi - lo) for x in xs]


class EmbeddingRanker:
    """Cosine similarity using any `Embedder`.

    Scores below `min_floor` become 0 (no match). The default floor is calibrated for
    config.DEFAULT_EMBEDDING_MODEL; pass min_floor=0.0 for raw cosine scores.
    """

    def __init__(
        self, embedder: Embedder, min_floor: float = DEFAULT_MIN_FLOOR_EMBEDDING
    ):
        self.embedder = embedder
        self.min_floor = min_floor

    def rank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        vecs = np.asarray(self.embedder.embed([query, *texts]), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        raw = (vecs[1:] @ vecs[0]).tolist()
        if self.min_floor > 0:
            return [float(s) if s >= self.min_floor else 0.0 for s in raw]
        return [float(max(0.0, s)) for s in raw]

    def without_floor(self) -> EmbeddingRanker:
        """Same model, raw cosine scores: for ordering, where the floor would turn scores into ties."""
        return EmbeddingRanker(self.embedder, min_floor=0.0)


class HybridRanker:
    """Embedding similarity blended with BM25. BM25 keeps exact identifiers
    (function names, error codes) from being lost by the embedding model."""

    def __init__(
        self,
        embedder: Embedder,
        alpha: float = 0.7,
        min_floor: float = DEFAULT_MIN_FLOOR_EMBEDDING,
    ):
        self.emb = EmbeddingRanker(embedder, min_floor=min_floor)
        self.lex = LexicalRanker()
        self.alpha = alpha

    def rank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        e = _minmax(self.emb.rank(query, texts))
        l = _minmax(self.lex.rank(query, texts))
        return [self.alpha * a + (1 - self.alpha) * b for a, b in zip(e, l)]

    def without_floor(self) -> HybridRanker:
        """Same blend, raw cosine scores: for ordering, where the floor would turn scores into ties."""
        return HybridRanker(self.emb.embedder, alpha=self.alpha, min_floor=0.0)
