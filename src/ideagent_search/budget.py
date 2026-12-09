"""Token estimation and budget packing."""

from __future__ import annotations

import math
import re

from .models import Passage


def estimate_tokens(text: str) -> int:
    """Cheap estimate (~4 chars/token). Good enough for budgeting."""
    return max(1, math.ceil(len(text) / 4))


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def pack(
    passages: list[Passage], max_tokens: int, max_per_url: int = 2
) -> list[Passage]:
    """Greedily keep the best passages that fit the budget.

    Drops near-exact duplicates and caps passages per URL so one page cannot
    crowd out the others.
    """
    chosen: list[Passage] = []
    seen: set[str] = set()
    per_url: dict[str, int] = {}
    used = 0
    for p in sorted(passages, key=lambda x: x.score, reverse=True):
        key = _norm(p.text)[:200]
        if key in seen or per_url.get(p.url, 0) >= max_per_url:
            continue
        t = p.tokens or estimate_tokens(p.text)
        if used + t > max_tokens:
            continue
        p.tokens = t
        chosen.append(p)
        seen.add(key)
        per_url[p.url] = per_url.get(p.url, 0) + 1
        used += t
    return chosen
