"""Step 2: pool the top POOL_DEPTH passages of every ranker per query -> sheet.json (what gets labelled).

Pooling (as in TREC) keeps labelling small: passages no ranker puts in its top POOL_DEPTH are
assumed non-relevant. Order inside the sheet is shuffled so labelling is not influenced by rank.
"""

import json
import pathlib
import random
import warnings

warnings.filterwarnings("ignore")
from common import CachedEmbedder

from ideagent_search import EmbeddingRanker, HybridRanker, LexicalRanker

HERE = pathlib.Path(__file__).parent
POOL_DEPTH = 5


def top_ids(ranker, query: str, passages: list[dict], k: int) -> list[str]:
    scores = ranker.rank(query, [p["text"] for p in passages])
    order = sorted(range(len(passages)), key=lambda i: scores[i], reverse=True)
    return [passages[i]["id"] for i in order[:k]]


def main() -> None:
    pool = json.loads((HERE / "pool.json").read_text())
    embedder = CachedEmbedder()
    rankers = [
        LexicalRanker(),
        EmbeddingRanker(embedder, min_floor=0.0),
        HybridRanker(embedder, min_floor=0.0),
    ]
    rng = random.Random(0)
    sheet: dict[str, list[dict]] = {}
    for query, passages in pool.items():
        ids = {i for r in rankers for i in top_ids(r, query, passages, POOL_DEPTH)}
        rows = [p for p in passages if p["id"] in ids]
        rng.shuffle(rows)
        sheet[query] = rows
        print(f"{len(rows):3} to label  {query}")
    embedder.save()
    (HERE / "sheet.json").write_text(json.dumps(sheet, indent=1))


main()
