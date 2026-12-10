"""Step 3: score every ranker against labels.json. Fully offline (pool.json + embed_cache.json).

Each ranker ranks the whole pooled candidate set of a query; passages without a label count as
grade 0 (pooling assumption). Grades: 2 = answers the query, 1 = related, 0 = not relevant.

Metrics, averaged per query group (exact / vague):
  nDCG@5  graded ranking quality
  P@5     share of the top 5 with grade >= 1
  R@5     share of all grade-2 passages found in the top 5
"""

import json
import math
import pathlib
import warnings

warnings.filterwarnings("ignore")
from common import CachedEmbedder

from ideagent_search import EmbeddingRanker, HybridRanker, LexicalRanker

HERE = pathlib.Path(__file__).parent
K = 5


def dcg(grades: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def score_query(
    ranker, query: str, passages: list[dict], labels: dict[str, int]
) -> tuple[float, float, float]:
    scores = ranker.rank(query, [p["text"] for p in passages])
    order = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    top = [labels.get(passages[i]["id"], 0) for i in order[:K]]
    ideal = sorted(labels.values(), reverse=True)[:K]
    n_best = sum(g == 2 for g in labels.values())
    ndcg = dcg(top) / dcg(ideal) if dcg(ideal) else 0.0
    precision = sum(g >= 1 for g in top) / K
    recall = sum(g == 2 for g in top) / n_best if n_best else 0.0
    return ndcg, precision, recall


def main() -> None:
    pool = json.loads((HERE / "pool.json").read_text())
    labels = json.loads((HERE / "labels.json").read_text())
    groups = json.loads((HERE / "queries.json").read_text())
    embedder = CachedEmbedder()
    rankers = {
        "lexical (BM25)": LexicalRanker(),
        "embedding": EmbeddingRanker(embedder, min_floor=0.0),
        "hybrid a=0.3": HybridRanker(embedder, alpha=0.3, min_floor=0.0),
        "hybrid a=0.5": HybridRanker(embedder, alpha=0.5, min_floor=0.0),
        "hybrid a=0.7": HybridRanker(embedder, alpha=0.7, min_floor=0.0),
    }
    print(f"{'ranker':16} {'group':6} {'nDCG@5':>7} {'P@5':>6} {'R@5':>6}")
    for name, ranker in rankers.items():
        for group, queries in [
            *groups.items(),
            ("all", [q for qs in groups.values() for q in qs]),
        ]:
            rows = [score_query(ranker, q, pool[q], labels[q]) for q in queries]
            n, p, r = (sum(col) / len(rows) for col in zip(*rows))
            print(f"{name:16} {group:6} {n:7.3f} {p:6.2f} {r:6.2f}")
    embedder.save()


main()
