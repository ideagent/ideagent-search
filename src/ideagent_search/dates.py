"""Publication dates: pick the most trustworthy one and turn it into a recency factor."""

from __future__ import annotations

import re
from datetime import date, timedelta

_MONTHS = {
    m: i
    for i, m in enumerate(
        (
            "jan",
            "feb",
            "mar",
            "apr",
            "may",
            "jun",
            "jul",
            "aug",
            "sep",
            "oct",
            "nov",
            "dec",
        ),
        start=1,
    )
}
# /2026/11/12/, /2026/11/, /2026/nov/03/
_URL_DATE = re.compile(
    r"/(20\d\d)/(\d\d|[a-z]{3})(?:/(\d\d))?(?=[/\-]|$)", re.IGNORECASE
)
_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
MAX_RECENCY_YEARS = 5  # older pages are penalised no further


def _valid(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(value: str | None) -> date | None:
    """Reads the leading YYYY-MM-DD of an ISO date or timestamp; None when absent or invalid."""
    match = _ISO_DATE.match(value or "")
    return _valid(*map(int, match.groups())) if match else None


def _after(value: str, limit: date) -> bool:
    parsed = parse_date(value)
    return parsed is not None and parsed > limit


def url_date(url: str) -> date | None:
    """Blog-style URLs carry the publication date in the path; a strong signal."""
    match = _URL_DATE.search(url)
    if not match:
        return None
    month_text = match.group(2).lower()
    month = int(month_text) if month_text.isdigit() else _MONTHS.get(month_text, 0)
    return _valid(int(match.group(1)), month, int(match.group(3) or 1))


def resolve_published(
    page_date: str | None,
    hit_date: str | None,
    url: str,
    today: date | None = None,
) -> str | None:
    """Best publication date from the page metadata, the search engine and the URL.

    A date in the future is metadata noise. When the URL names a date and the page metadata
    names another year, the URL wins: metadata often holds a template or crawl date.
    """
    today = today or date.today()
    limit = today + timedelta(days=1)
    candidates = [d for d in (page_date, hit_date) if d and not _after(d, limit)]
    from_url = url_date(url)
    if from_url and from_url <= limit:
        agreeing = [
            d for d in candidates if (parse_date(d) or from_url).year == from_url.year
        ]
        return agreeing[0] if agreeing else from_url.isoformat()
    return candidates[0] if candidates else None


def recency_factor(
    published: str | None, penalty: float, today: date | None = None
) -> float:
    """1.0 for unknown or recent (<= 1 year) pages, falling linearly to 1 - penalty at 5 years."""
    parsed = parse_date(published)
    if parsed is None or penalty <= 0:
        return 1.0
    age_years = ((today or date.today()) - parsed).days / 365.25
    stale = min(max(age_years - 1, 0), MAX_RECENCY_YEARS - 1) / (MAX_RECENCY_YEARS - 1)
    return 1.0 - penalty * stale
