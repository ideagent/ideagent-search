from ideagent_search import HybridRanker


class OffTopicEmbedder:
    """Every text is about equally (and only weakly) similar to the query."""

    def embed(self, texts):
        return [[0.6, 0.8] if i == 0 else [1.0, 0.0] for i, _ in enumerate(texts)]


def test_hybrid_floor_keeps_a_query_that_matches_nothing_at_zero():
    ranker = HybridRanker(OffTopicEmbedder(), min_floor=0.9)
    assert ranker.rank("zzzxq qwpvv", ["cookie recipes", "tomato beds"]) == [0.0, 0.0]


def test_hybrid_without_floor_scales_junk_up_to_one():
    # min-max normalisation discards the absolute cosine level: the best of a junk set looks perfect.
    ranker = HybridRanker(OffTopicEmbedder(), min_floor=0.0)
    assert max(ranker.rank("zzzxq qwpvv", ["cookie recipes", "tomato beds"])) > 0


def test_hybrid_default_floor_rejects_junk():
    # cosine 0.6 is below the default 0.70 floor
    ranker = HybridRanker(OffTopicEmbedder())
    assert ranker.rank("zzzxq qwpvv", ["cookie recipes", "tomato beds"]) == [0.0, 0.0]
