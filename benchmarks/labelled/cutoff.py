"""Which min_relative suits which ranker? Offline, on the labelled pool.

Mimics the end of WebSearch.search: score every candidate, drop those below
min_relative * best score, then pack() into the token budget. Reports, summed over all queries:
  tokens      tokens returned
  kept        passages returned
  precision   share of returned passages with grade >= 1
  recall2     share of all grade-2 passages that were returned
Raw cosine scores sit in a narrow band (about 0.5-0.85), so a fraction of the best score
filters far less than it does for BM25: this script shows the effect.
"""

import json
import pathlib
import warnings

warnings.filterwarnings("ignore")
from common import CachedEmbedder

from ideagent_search import (
    EmbeddingRanker,
    HybridRanker,
    LexicalRanker,
    Passage,
    estimate_tokens,
    pack,
)

HERE = pathlib.Path(__file__).parent
MAX_TOKENS = 800
PASSAGES_PER_URL = 2
RELATIVE_CUTOFFS = (None, 0.4, 0.55, 0.7, 0.8, 0.85, 0.9)


def returned(
    ranker, query: str, rows: list[dict], min_relative: float | None
) -> list[tuple[str, Passage]]:
    """(row id, passage) pairs that the pipeline would return for this query."""
    scores = ranker.rank(query, [r["text"] for r in rows])
    passages = [
        Passage(r["text"], r["url"], r["title"], float(s), estimate_tokens(r["text"]))
        for r, s in zip(rows, scores)
    ]
    ids = {id(p): r["id"] for p, r in zip(passages, rows)}
    if min_relative is not None:
        cutoff = min_relative * max(p.score for p in passages)
        passages = [p for p in passages if p.score >= cutoff]
    return [(ids[id(p)], p) for p in pack(passages, MAX_TOKENS, PASSAGES_PER_URL)]


def main() -> None:
    pool = json.loads((HERE / "pool.json").read_text())
    labels = json.loads((HERE / "labels.json").read_text())
    embedder = CachedEmbedder()
    rankers = {
        "lexical (BM25)": LexicalRanker(),
        "embedding": EmbeddingRanker(embedder, min_floor=0.0),
        "hybrid a=0.7": HybridRanker(embedder, alpha=0.7, min_floor=0.0),
    }
    print(
        f"{'ranker':16} {'min_rel':>7} {'tokens':>7} {'kept':>5} {'precision':>9} {'recall2':>8}"
    )
    for name, ranker in rankers.items():
        for rel in RELATIVE_CUTOFFS:
            tokens = kept = good = found = total2 = 0
            for query, rows in pool.items():
                chosen = returned(ranker, query, rows, rel)
                grades = [labels[query].get(row_id, 0) for row_id, _ in chosen]
                tokens += sum(p.tokens for _, p in chosen)
                kept += len(chosen)
                good += sum(g >= 1 for g in grades)
                found += sum(g == 2 for g in grades)
                total2 += sum(g == 2 for g in labels[query].values())
            print(
                f"{name:16} {rel!s:>7} {tokens:7} {kept:5} {good / max(kept, 1):9.2f} {found / total2:8.2f}"
            )
    embedder.save()


main()
