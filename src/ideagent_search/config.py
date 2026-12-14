"""Tuning defaults for AgentWebSearch, with optional overrides from a JSON file.

Precedence: keyword overrides > JSON file > the constants below.

The JSON file is flat: every key is one of `KEYS`, e.g. {"max_tokens": 800}.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .embed import DEFAULT_MODEL

DEFAULT_MAX_TOKENS = 500
# Pages read in full, chunked and ranked against the query.
DEFAULT_FETCH_TOP = 10
# Hits asked from each search engine; the composite merges them (up to 2 x 5 = 10 pages).
DEFAULT_MAX_RESULTS = 5
DEFAULT_TRIM_RELATIVE = 0.7
DEFAULT_TRIM_CONTEXT = 0
DEFAULT_AUTO_FRESHNESS = True
DEFAULT_RECENCY_PENALTY = 0.3
# BM25 scores spread out, so half the best score is a useful cutoff.
DEFAULT_MIN_RELATIVE_LEXICAL = 0.5
# Cosine scores are bunched together, so the cutoff has to be much closer to the best.
DEFAULT_MIN_RELATIVE_EMBEDDING = 0.85
# Absolute cosine floor, calibrated for DEFAULT_EMBEDDING_MODEL only.
DEFAULT_MIN_FLOOR_EMBEDDING = 0.70
DEFAULT_EMBEDDING_MODEL = DEFAULT_MODEL
# Cross-encoder that re-scores the best passages by reading query and passage together.
# None turns re-ranking off (the cosine gates above then decide).
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
# Passages (best by raw cosine) the cross-encoder re-scores: ~30 ms each on CPU.
DEFAULT_RERANK_TOP_K = 40
# Cross-encoder logit below which a passage is dropped. Calibrated for DEFAULT_RERANK_MODEL on
# benchmarks/labelled: keeps every "answers the query" passage, drops about half of the rest.
DEFAULT_RERANK_MIN_SCORE = -2.0


@dataclass(frozen=True)
class TrimConfig:
    """Sentence-level trimming inside each kept passage. relative=None keeps whole chunks."""

    relative: float | None = DEFAULT_TRIM_RELATIVE
    context: int = DEFAULT_TRIM_CONTEXT


@dataclass(frozen=True)
class RankConfig:
    """Passage gates. Which min_relative applies depends on the ranker type."""

    min_relative_lexical: float = DEFAULT_MIN_RELATIVE_LEXICAL
    min_relative_embedding: float = DEFAULT_MIN_RELATIVE_EMBEDDING
    min_floor: float = DEFAULT_MIN_FLOOR_EMBEDDING
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    recency_penalty: float = DEFAULT_RECENCY_PENALTY


@dataclass(frozen=True)
class RerankConfig:
    """Cross-encoder re-ranking. When on, it replaces min_floor / min_relative for passages."""

    model: str | None = DEFAULT_RERANK_MODEL
    top_k: int = DEFAULT_RERANK_TOP_K
    min_score: float = DEFAULT_RERANK_MIN_SCORE


@dataclass(frozen=True)
class SearchConfig:
    max_tokens: int = DEFAULT_MAX_TOKENS
    fetch_top: int = DEFAULT_FETCH_TOP
    max_results: int = DEFAULT_MAX_RESULTS
    auto_freshness: bool = DEFAULT_AUTO_FRESHNESS
    trim: TrimConfig = TrimConfig()
    rank: RankConfig = RankConfig()
    rerank: RerankConfig = RerankConfig()

    def to_dict(self) -> dict[str, Any]:
        """The flat key -> value form used by the JSON file."""
        return {
            "max_tokens": self.max_tokens,
            "fetch_top": self.fetch_top,
            "max_results": self.max_results,
            "auto_freshness": self.auto_freshness,
            "trim_relative": self.trim.relative,
            "trim_context": self.trim.context,
            "min_relative_lexical": self.rank.min_relative_lexical,
            "min_relative_embedding": self.rank.min_relative_embedding,
            "min_floor": self.rank.min_floor,
            "embedding_model": self.rank.embedding_model,
            "recency_penalty": self.rank.recency_penalty,
            "rerank_model": self.rerank.model,
            "rerank_top_k": self.rerank.top_k,
            "rerank_min_score": self.rerank.min_score,
        }


DEFAULT_CONFIG = SearchConfig()
KEYS = tuple(DEFAULT_CONFIG.to_dict())
_FRACTIONS = (
    "trim_relative",
    "min_relative_lexical",
    "min_relative_embedding",
    "min_floor",
    "recency_penalty",
)


def load_config(path: str | Path | None = None, **overrides: Any) -> SearchConfig:
    """Constants, then the JSON file at `path` (if given), then `overrides`."""
    values = DEFAULT_CONFIG.to_dict()
    from_file = _read_json(path) if path is not None else {}
    for source in (from_file, overrides):
        _check_keys(source)
        values.update(source)
    changed_model = values["embedding_model"] != DEFAULT_EMBEDDING_MODEL
    floor_given = "min_floor" in from_file or "min_floor" in overrides
    if changed_model and not floor_given:
        raise ValueError(
            f"min_floor is calibrated for {DEFAULT_EMBEDDING_MODEL}; "
            f"set min_floor explicitly for embedding_model={values['embedding_model']!r}"
        )
    _validate(values)
    return SearchConfig(
        max_tokens=values["max_tokens"],
        fetch_top=values["fetch_top"],
        max_results=values["max_results"],
        auto_freshness=values["auto_freshness"],
        trim=TrimConfig(
            relative=values["trim_relative"], context=values["trim_context"]
        ),
        rank=RankConfig(
            min_relative_lexical=values["min_relative_lexical"],
            min_relative_embedding=values["min_relative_embedding"],
            min_floor=values["min_floor"],
            embedding_model=values["embedding_model"],
            recency_penalty=values["recency_penalty"],
        ),
        rerank=RerankConfig(
            model=values["rerank_model"],
            top_k=values["rerank_top_k"],
            min_score=values["rerank_min_score"],
        ),
    )


def _read_json(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"{path}: config must be a JSON object, got {type(data).__name__}"
        )
    return data


def _check_keys(values: dict[str, Any]) -> None:
    unknown = sorted(set(values) - set(KEYS))
    if unknown:
        raise ValueError(
            f"unknown config key(s) {unknown}; valid keys: {', '.join(KEYS)}"
        )


def _validate(values: dict[str, Any]) -> None:
    for key in ("max_tokens", "fetch_top", "max_results", "trim_context", "rerank_top_k"):
        if isinstance(values[key], bool) or not isinstance(values[key], int):
            raise ValueError(f"{key} must be an integer, got {values[key]!r}")
    for key in ("max_tokens", "fetch_top", "max_results", "rerank_top_k"):
        if values[key] <= 0:
            raise ValueError(f"{key} must be > 0, got {values[key]}")
    if values["trim_context"] < 0:
        raise ValueError(f"trim_context must be >= 0, got {values['trim_context']}")
    if not isinstance(values["auto_freshness"], bool):
        raise ValueError(
            f"auto_freshness must be true or false, got {values['auto_freshness']!r}"
        )
    model = values["embedding_model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"embedding_model must be a non-empty string, got {model!r}")
    rerank_model = values["rerank_model"]  # None turns re-ranking off
    if rerank_model is not None and (
        not isinstance(rerank_model, str) or not rerank_model.strip()
    ):
        raise ValueError(
            f"rerank_model must be a non-empty string or null, got {rerank_model!r}"
        )
    min_score = values["rerank_min_score"]  # a logit: any real number
    if isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise ValueError(f"rerank_min_score must be a number, got {min_score!r}")
    for key in _FRACTIONS:
        value = values[key]
        if key == "trim_relative" and value is None:
            continue  # None turns trimming off
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number, got {value!r}")
        if not 0 <= value <= 1:
            raise ValueError(f"{key} must be between 0 and 1, got {value}")
