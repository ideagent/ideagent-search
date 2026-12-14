"""Trim a passage down to the sentences that matter for the query."""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")
_HEADING = re.compile(r"^#{1,6}\s+\S")
GAP = "[...]"  # marks removed text between two kept units


# def split_units(text: str) -> list[str]:
#     """Sentences, list items and whole code fences; a heading is glued to the unit after it."""
#     units: list[str] = []
#     code: list[str] = []
#     in_fence = False
#     for line in text.splitlines():
#         if line.strip().startswith("```"):
#             in_fence = not in_fence
#             code.append(line)
#             if not in_fence:
#                 units.append("\n".join(code))
#                 code = []
#         elif in_fence:
#             code.append(line)
#         elif line.strip():
#             units.extend(s for s in _SENTENCE_END.split(line.strip()) if s)
#     if code:  # fence never closed
#         units.append("\n".join(code))
#     return _glue_headings(units)


def split_units(text: str) -> list[str]:
    """Sentences, list items, code fences and tables; a heading is glued to the unit after it."""
    units: list[str] = []
    code: list[str] = []
    table: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            if table:
                units.append("\n".join(table))
                table = []
            in_fence = not in_fence
            code.append(line)
            if not in_fence:
                units.append("\n".join(code))
                code = []
        elif in_fence:
            code.append(line)
        elif line.strip().startswith("|"):
            table.append(line)
        else:
            if table:
                units.append("\n".join(table))
                table = []
            if line.strip():
                units.extend(s for s in _SENTENCE_END.split(line.strip()) if s)
    if code:  # fence never closed
        units.append("\n".join(code))
    if table:  # table at end of text
        units.append("\n".join(table))
    return _glue_headings(units)


def _glue_headings(units: list[str]) -> list[str]:
    out: list[str] = []
    pending = ""
    for unit in units:
        if _HEADING.match(unit) and "\n" not in unit and len(unit) < 120:
            pending = f"{pending}\n{unit}" if pending else unit
            continue
        out.append(f"{pending}\n{unit}" if pending else unit)
        pending = ""
    if pending:
        out.append(pending)
    return out


def select_units(
    units: list[str], scores: list[float], relative: float = 0.5, context: int = 0
) -> str:
    """Keep the units whose score is in the top part of this passage's own score range.

    Scores are min-max scaled within the passage, so this works for BM25 (0 = no match) and
    for cosine similarity (all scores bunched together). `context` keeps that many neighbours
    of each kept unit. Removed stretches are marked with GAP.

    Returns "" when no unit matches (best score <= 0). When every unit scores the same
    positive value there is nothing to rank on, so the whole passage is kept.
    """
    low, high = min(scores), max(scores)
    if high <= 0:
        return ""
    if high - low < 1e-12:
        return "\n".join(units)
    keep = {i for i, s in enumerate(scores) if (s - low) / (high - low) >= relative}
    keep = {
        j
        for i in keep
        for j in range(i - context, i + context + 1)
        if 0 <= j < len(units)
    }
    parts: list[str] = []
    for i in sorted(keep):
        if parts and i - 1 not in keep:
            parts.append(GAP)
        parts.append(units[i])
    return "\n".join(parts)
