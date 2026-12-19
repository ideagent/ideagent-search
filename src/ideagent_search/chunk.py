"""Split cleaned text into passages without breaking code fences or tables."""

from __future__ import annotations

import re

_HEADING = re.compile(r"^#{1,6}\s+\S")


def _blocks(text: str) -> list[str]:
    blocks: list[str] = []
    cur: list[str] = []
    in_fence = False
    in_table = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        stripped = line.strip()
        if not in_fence:
            is_table_line = stripped.startswith("|")
            if is_table_line != in_table and cur:
                if not all(_HEADING.match(ln.strip()) for ln in cur if ln.strip()):
                    blocks.append("\n".join(cur).strip())
                    cur = []
            in_table = is_table_line
        if not stripped and not in_fence:
            if cur:
                blocks.append("\n".join(cur).strip())
                cur = []
            in_table = False
            continue
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur).strip())
    return _attach_headings([b for b in blocks if b])


def _is_table(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    while lines and _HEADING.match(lines[0]):
        lines.pop(0)
    return len(lines) >= 2 and all(ln.startswith("|") for ln in lines)


def _in_fence(block: str) -> bool:
    """True when the block is one (possibly unclosed) code fence."""
    lines = [ln for ln in block.splitlines() if ln.strip()]
    return bool(lines) and lines[0].strip().startswith("```") and lines[-1].strip().startswith("```")


def _is_heading_only(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return bool(lines) and all(_HEADING.match(ln) for ln in lines)


def _attach_headings(blocks: list[str]) -> list[str]:
    """Glue heading-only blocks to the block that follows, so a heading is never
    separated from its body. A heading at the very end stays alone (dropped later)."""
    out: list[str] = []
    pending = ""
    for block in blocks:
        if _is_heading_only(block):
            pending = f"{pending}\n{block}" if pending else block
            continue
        out.append(f"{pending}\n{block}" if pending else block)
        pending = ""
    if pending:
        out.append(pending)
    return out


def _hard_split(block: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    cur = ""
    for line in block.splitlines():
        while len(line) > max_chars:  # very long single line
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(line[:max_chars])
            line = line[max_chars:]
        if len(cur) + len(line) + 1 > max_chars and cur and not _is_heading_only(cur):
            parts.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        parts.append(cur)
    return parts


# def chunk_text(text: str, max_chars: int = 1000, min_chars: int = 60) -> list[str]:
#     """Paragraph-aware chunking. Code fences stay whole unless larger than max_chars."""
#     chunks: list[str] = []
#     cur = ""
#     for block in _blocks(text):
#         pieces = [block] if len(block) <= max_chars else _hard_split(block, max_chars)
#         for piece in pieces:
#             if cur and len(cur) + len(piece) + 2 > max_chars:
#                 chunks.append(cur)
#                 cur = piece
#             else:
#                 cur = f"{cur}\n\n{piece}" if cur else piece
#     if cur:
#         chunks.append(cur)
#     # merge a tiny trailing chunk into its predecessor
#     if (
#         len(chunks) > 1
#         and len(chunks[-1]) < min_chars
#         and len(chunks[-2]) + len(chunks[-1]) + 2 <= max_chars
#     ):
#         tail = chunks.pop()
#         chunks[-1] = f"{chunks[-1]}\n\n{tail}"
#     return [c for c in chunks if not _is_heading_only(c)]


def chunk_text(
    text: str, max_chars: int = 1000, min_chars: int = 60, max_block_chars: int = 1200
) -> list[str]:
    """Paragraph-aware chunking. Code fences and tables stay whole unless larger than
    `max_chars` (then split) or `max_block_chars` (then cut at the head, keeping the
    top of a table/fence where the summary rows live)."""
    chunks: list[str] = []
    cur = ""
    for block in _blocks(text):
        if max_block_chars and len(block) > max_block_chars and (
            _is_table(block) or _in_fence(block)
        ):
            block = block[:max_block_chars]
        if _is_table(block):
            pieces = [block]
        else:
            pieces = [block] if len(block) <= max_chars else _hard_split(block, max_chars)
        for piece in pieces:
            if cur and len(cur) + len(piece) + 2 > max_chars:
                chunks.append(cur)
                cur = piece
            else:
                cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    # merge a tiny trailing chunk into its predecessor
    if (
        len(chunks) > 1
        and len(chunks[-1]) < min_chars
        and len(chunks[-2]) + len(chunks[-1]) + 2 <= max_chars
    ):
        tail = chunks.pop()
        chunks[-1] = f"{chunks[-1]}\n\n{tail}"
    return [c for c in chunks if not _is_heading_only(c)]
