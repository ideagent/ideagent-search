import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from ideagent_search import (
    AgentWebSearch,
    CompositeProvider,
    EmbeddingRanker,
    HybridRanker,
    LexicalRanker,
    Reranker,
    SearchConfig,
    SearchHit,
    load_config,
    reranker_from_config,
)
from ideagent_search import config as cfg
from ideagent_search import rerank as rerank_module
from ideagent_search.compress import GAP, select_units, split_units

ROOT = Path(__file__).resolve().parents[1]
QUERY = "widget setup"


class StubEmbedder:
    """Whole passages (multi-line) match the query; single sentences do not."""

    def embed(self, texts):
        return [[1.0, 0.0] if t == QUERY or "\n" in t else [0.0, 1.0] for t in texts]


class StubScorer:
    def score(self, query, texts):
        return [0.0 for _ in texts]


STUB_RERANKER = Reranker(StubScorer())  # so factory tests never load the real model


class StubProvider:
    returns_passages = False

    async def search(self, query, max_results=8, *, freshness=None):
        return [SearchHit("Widget", "https://example.com/w", "widget setup guide")]


def write_json(tmp_path, data) -> str:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    return str(path)


def test_constants_are_used_without_file_or_kwargs():
    config = load_config()
    assert config == SearchConfig()
    assert config.max_tokens == cfg.DEFAULT_MAX_TOKENS
    assert config.trim.relative == cfg.DEFAULT_TRIM_RELATIVE
    assert config.rank.min_relative_embedding == cfg.DEFAULT_MIN_RELATIVE_EMBEDDING
    assert config.rank.min_floor == cfg.DEFAULT_MIN_FLOOR_EMBEDDING
    assert config.rank.recency_penalty == cfg.DEFAULT_RECENCY_PENALTY
    assert config.rerank.model == cfg.DEFAULT_RERANK_MODEL
    assert config.rerank.top_k == cfg.DEFAULT_RERANK_TOP_K
    assert config.rerank.min_score == cfg.DEFAULT_RERANK_MIN_SCORE


def test_rerank_model_null_turns_reranking_off(tmp_path):
    config = load_config(write_json(tmp_path, {"rerank_model": None}))
    assert config.rerank.model is None
    assert reranker_from_config(config.rerank) is None


def test_json_overrides_constant_and_kwarg_overrides_json(tmp_path):
    path = write_json(tmp_path, {"max_tokens": 800, "trim_context": 1})
    assert load_config(path).max_tokens == 800
    config = load_config(path, max_tokens=300)
    assert config.max_tokens == 300
    assert config.trim.context == 1


def test_unknown_json_key_is_named(tmp_path):
    path = write_json(tmp_path, {"min_relativ": 0.5})
    with pytest.raises(ValueError, match="min_relativ") as err:
        load_config(path)
    assert "min_relative_lexical" in str(err.value)  # lists the valid keys


def test_unknown_kwarg_is_named():
    with pytest.raises(ValueError, match="max_token"):
        load_config(max_token=10)


@pytest.mark.parametrize(
    "bad",
    [
        {"min_relative_embedding": 1.5},
        {"min_floor": -0.1},
        {"max_tokens": 0},
        {"max_tokens": 1.5},
        {"trim_context": -1},
        {"auto_freshness": "yes"},
        {"recency_penalty": True},
        {"embedding_model": ""},
        {"fetch_top": 0},
        {"max_results": -1},
        {"max_results": 2.5},
        {"rerank_model": ""},
        {"rerank_top_k": 0},
        {"rerank_top_k": True},
        {"rerank_min_score": "low"},
    ],
)
def test_invalid_values_raise(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        load_config(**bad)


def test_json_must_be_an_object(tmp_path):
    with pytest.raises(ValueError, match="JSON object"):
        load_config(write_json(tmp_path, [1, 2]))


def test_trim_relative_null_turns_trimming_off(tmp_path):
    assert (
        load_config(write_json(tmp_path, {"trim_relative": None})).trim.relative is None
    )


def test_changing_model_requires_a_floor():
    with pytest.raises(ValueError, match="min_floor"):
        load_config(embedding_model="other/model")
    assert (
        load_config(embedding_model="other/model", min_floor=0.5).rank.min_floor == 0.5
    )


def test_example_file_matches_defaults():
    assert load_config(ROOT / "examples" / "ideagent_search.json") == SearchConfig()


def test_embedding_rankers_get_embedding_defaults():
    for ranker in (EmbeddingRanker(StubEmbedder()), HybridRanker(StubEmbedder())):
        ws = AgentWebSearch(StubProvider(), ranker)
        assert ws.min_relative == 0.85
    assert EmbeddingRanker(StubEmbedder()).min_floor == 0.70


def test_lexical_ranker_gets_lexical_defaults_and_no_floor():
    ws = AgentWebSearch(StubProvider(), LexicalRanker())
    assert ws.min_relative == 0.5
    assert not hasattr(ws.ranker, "min_floor")
    assert AgentWebSearch(StubProvider()).min_relative == 0.5


def test_agent_kwarg_overrides_config(tmp_path):
    config = load_config(write_json(tmp_path, {"max_tokens": 900}))
    ws = AgentWebSearch(StubProvider(), config=config, max_tokens=200, min_relative=0.3)
    assert ws.max_tokens == 200
    assert ws.min_relative == 0.3


def test_default_and_from_config_build_from_config(tmp_path):
    path = write_json(
        tmp_path,
        {"min_floor": 0.6, "min_relative_embedding": 0.9, "rerank_model": None},
    )
    ws = AgentWebSearch.from_config(path, embedder=StubEmbedder())
    assert ws.ranker.min_floor == 0.6
    assert ws.min_relative == 0.9
    assert ws.recency_penalty == cfg.DEFAULT_RECENCY_PENALTY
    assert ws.reranker is None


def test_default_builds_the_reranker_from_config(tmp_path, monkeypatch):
    monkeypatch.setattr(rerank_module, "CrossEncoderScorer", lambda model: ("scorer", model))
    path = write_json(tmp_path, {"rerank_top_k": 12, "rerank_min_score": -1.5})
    ws = AgentWebSearch.from_config(path, embedder=StubEmbedder())
    assert ws.reranker.scorer == ("scorer", cfg.DEFAULT_RERANK_MODEL)
    assert (ws.reranker.top_k, ws.reranker.min_score) == (12, -1.5)
    assert AgentWebSearch(StubProvider()).reranker is None  # only default() turns it on


def test_page_counts_come_from_config(tmp_path):
    ws = AgentWebSearch(StubProvider())
    assert ws.fetch_top == cfg.DEFAULT_FETCH_TOP == 10
    assert ws.max_hits == 2 * cfg.DEFAULT_FETCH_TOP
    path = write_json(tmp_path, {"fetch_top": 4, "max_results": 3})
    ws = AgentWebSearch.from_config(
        path, embedder=StubEmbedder(), reranker=STUB_RERANKER
    )
    assert ws.fetch_top == 4
    assert ws.max_hits == 8
    assert isinstance(ws.provider, CompositeProvider)
    assert ws.provider.per_provider == 3


def test_select_units_returns_empty_when_nothing_matches():
    assert select_units(["a.", "b."], [0.0, 0.0], 0.7) == ""


def test_select_units_keeps_whole_text_on_true_tie():
    assert select_units(["a.", "b."], [0.4, 0.4], 0.7) == "a.\nb."


def test_select_units_still_trims_when_scores_differ():
    assert select_units(["a.", "b.", "c."], [1.0, 0.0, 1.0], 0.7) == f"a.\n{GAP}\nc."


def test_split_units_keeps_tables_intact():
    text = (
        "Introduction sentence.\n\n"
        "| Header 1 | Header 2 |\n"
        "| --- | --- |\n"
        "| Val 1 | Val 2 |\n"
        "| Val 3 | Val 4 |\n\n"
        "Concluding sentence."
    )
    units = split_units(text)
    assert len(units) == 3
    assert units[0] == "Introduction sentence."
    assert units[1] == (
        "| Header 1 | Header 2 |\n"
        "| --- | --- |\n"
        "| Val 1 | Val 2 |\n"
        "| Val 3 | Val 4 |"
    )
    assert units[2] == "Concluding sentence."


def test_split_units_glues_heading_to_table():
    text = (
        "## Comparison Table\n"
        "| Col A | Col B |\n"
        "| --- | --- |\n"
        "| 1 | 2 |"
    )
    units = split_units(text)
    assert len(units) == 1
    assert units[0] == (
        "## Comparison Table\n"
        "| Col A | Col B |\n"
        "| --- | --- |\n"
        "| 1 | 2 |"
    )


async def test_pipeline_drops_passage_with_no_matching_sentence():
    async def fetch(urls):
        html = """<html><body><article>
        <p>Widget setup is described in the manual for every model we sell.</p>
        <p>Remove the cover, connect the cable and press the button twice.</p>
        <p>The light turns green once the widget is ready to be used.</p>
        </article></body></html>"""
        return {u: html for u in urls}

    ranker = EmbeddingRanker(StubEmbedder())
    untrimmed = AgentWebSearch(
        StubProvider(), ranker, fetch_many=fetch, trim_relative=None
    )
    assert (await untrimmed.search(QUERY)).passages  # the passage passes the gates
    ws = AgentWebSearch(StubProvider(), ranker, fetch_many=fetch)
    # but no single sentence clears the floor, so trimming empties and drops it
    assert (await ws.search(QUERY)).passages == []


def load_cli() -> Any:
    """Load scripts/try_search.py as a module (it is a script, not a package)."""
    spec = importlib.util.spec_from_file_location(
        "try_search", ROOT / "scripts" / "try_search.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_uses_loaded_config(tmp_path):
    cli = load_cli()
    path = write_json(tmp_path, {"max_tokens": 321, "min_relative_lexical": 0.4})
    ws = cli.build_search("http://searx:8080", False, path)
    assert ws.max_tokens == 321
    assert ws.min_relative == 0.4
    default = cli.build_search("http://searx:8080", False)
    assert default.max_tokens == cfg.DEFAULT_MAX_TOKENS


def test_cli_parses_config_flag(tmp_path, monkeypatch):
    cli = load_cli()
    seen = {}

    async def fake_run(query, searxng_url, use_embed, as_json, config_path):
        seen["config"] = config_path

    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["try_search.py", "q", "--config", "x.json"])
    cli.main()
    assert seen["config"] == "x.json"
