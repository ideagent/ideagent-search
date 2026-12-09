"""Main-content extraction (strips navigation, ads, footers)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Page:
    title: str
    text: str
    published: str | None = None


def extract_page(html: str, url: str | None = None) -> Page | None:
    import trafilatura

    try:
        text = trafilatura.extract(
            html,
            url=url,
            output_format="markdown",
            include_comments=False,
            include_tables=True,
            include_formatting=True,
            favor_precision=True,
        )
    except Exception:  # noqa: BLE001  # trafilatura can raise on malformed HTML; try recall mode
        text = None
    if not text:
        try:
            text = trafilatura.extract(html, url=url, favor_recall=True)
        except Exception:  # noqa: BLE001  # malformed HTML: treat as no content
            text = None
    if not text:
        return None
    title = ""
    published = None
    try:
        meta = trafilatura.extract_metadata(html)
        if meta:
            title = (meta.title or "").strip()
            published = (meta.date or "").strip() or None
    except Exception:  # metadata is optional; keep the text
        logger.debug("metadata extraction failed for %s", url, exc_info=True)
    return Page(title=title, text=text, published=published)
