"""Plain data types shared by providers, the pipeline and callers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    score: float | None = None
    published: str | None = None
    source: str = ""


@dataclass
class Passage:
    text: str
    url: str
    title: str
    score: float
    tokens: int = 0
    published: str | None = None  # from the search hit, when the engine reports a date


@dataclass
class SearchResponse:
    query: str
    passages: list[Passage] = field(default_factory=list)
    tokens: int = 0
    pages_fetched: int = 0

    def to_dict(self) -> dict:
        """Compact JSON-friendly form: passages grouped by source URL."""
        grouped: dict[str, dict] = {}
        for p in self.passages:
            g = grouped.setdefault(
                p.url, {"title": p.title, "url": p.url, "passages": []}
            )
            if p.published:
                g["published"] = p.published
            g["passages"].append(p.text)
        return {
            "query": self.query,
            "results": list(grouped.values()),
            "tokens": self.tokens,
        }

    def to_markdown(self) -> str:
        """Compact text form for feeding straight to an LLM."""
        if not self.passages:
            return f"No relevant results for: {self.query}"
        out: list[str] = []
        for i, r in enumerate(self.to_dict()["results"], 1):
            out.append(f"[{i}] {r['title']} - {r['url']}")
            out.extend(f"- {t}" for t in r["passages"])
        return "\n".join(out)
