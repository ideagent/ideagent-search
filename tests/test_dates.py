from datetime import date

import pytest

from ideagent_search import SearchHit, WebSearch
from ideagent_search.dates import (
    parse_date,
    recency_factor,
    resolve_published,
    url_date,
)

TODAY = date(2026, 12, 8)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://blog.rust-lang.org/2026/11/12/Rust-1.100.0/", date(2026, 11, 12)),
        ("https://geshan.com.np/blog/2024/02/docker-compose/", date(2024, 2, 1)),
        (
            "https://www.djangoproject.com/weblog/2026/nov/03/security/",
            date(2026, 11, 3),
        ),
        ("https://docs.sqlalchemy.org/en/20/tutorial/", None),
        ("https://x.io/2026/13/40/post", None),
    ],
)
def test_url_date(url, expected):
    assert url_date(url) == expected


def test_parse_date_reads_iso_dates_and_timestamps_only():
    assert parse_date("2026-11-13T10:33:56") == date(2026, 11, 13)
    assert parse_date("Nov 13 2026") is None
    assert parse_date(None) is None


def test_url_date_wins_over_page_metadata_from_another_year():
    url = "https://blog.example/2026/10/post"
    assert resolve_published("2022-10-03", None, url, TODAY) == "2026-10-01"
    assert resolve_published("2026-10-14", None, url, TODAY) == "2026-10-14"


def test_future_dates_are_dropped_and_hit_date_is_the_fallback():
    assert (
        resolve_published("2031-01-01", "2026-05-01", "https://x.io/a", TODAY)
        == "2026-05-01"
    )
    assert resolve_published("2031-01-01", None, "https://x.io/a", TODAY) is None
    assert resolve_published("", None, "https://x.io/a", TODAY) is None


def test_page_date_is_kept_when_the_url_has_no_date():
    assert (
        resolve_published("2019-04-01", None, "https://x.io/a", TODAY) == "2019-04-01"
    )


def test_recency_factor_is_neutral_for_recent_unknown_or_disabled():
    assert recency_factor("2026-06-01", 0.3, TODAY) == 1.0
    assert recency_factor(None, 0.3, TODAY) == 1.0
    assert recency_factor("2010-01-01", 0.0, TODAY) == 1.0


def test_recency_factor_falls_to_one_minus_penalty_at_five_years():
    assert recency_factor("2021-12-08", 0.3, TODAY) == pytest.approx(0.7, abs=0.01)
    assert recency_factor("2001-01-01", 0.3, TODAY) == pytest.approx(0.7)
    mid = recency_factor("2024-12-08", 0.3, TODAY)
    assert 0.7 < mid < 1.0


class DatedHits:
    returns_passages = False

    async def search(self, query, max_results=8):
        return [
            SearchHit(
                "Old release notes",
                "https://old.example/notes",
                "latest release notes version changelog from the archive",
                published="2012-01-01",
            ),
            SearchHit(
                "New release notes",
                "https://new.example/notes",
                "latest release notes version changelog from today",
                published=date.today().isoformat(),
            ),
        ]


async def no_pages(urls):
    return {u: None for u in urls}


async def test_recency_penalty_puts_the_fresh_page_first_on_temporal_queries():
    ws = WebSearch(
        DatedHits(), fetch_many=no_pages, recency_penalty=0.3, min_relative=None
    )
    r = await ws.search("latest release notes")
    assert r.passages[0].url == "https://new.example/notes"


async def test_recency_penalty_is_ignored_on_evergreen_queries():
    penalised = WebSearch(
        DatedHits(), fetch_many=no_pages, recency_penalty=0.9, min_relative=None
    )
    plain = WebSearch(DatedHits(), fetch_many=no_pages, min_relative=None)
    a, b = await penalised.search("notes"), await plain.search("notes")
    assert [(p.url, p.score) for p in a.passages] == [
        (p.url, p.score) for p in b.passages
    ]
    assert len(a.passages) == 2
