"""Recursive character splitter (same idea as the notebooks' RecursiveCharacterTextSplitter, with no dependencies)."""
from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(seps):
        if sep in text:
            raw = text.split(sep)
            parts = [p + sep for p in raw[:-1]] + [raw[-1]]                # keep every separator, or words glue together
            out: list[str] = []
            for p in parts:
                out.extend(_split(p, size, seps[i + 1:]) if len(p) > size else [p])
            return out
    return [text[i:i + size] for i in range(0, len(text), size)]       # no separator at all: hard cut


def chunk_text(text: str, size: int = 1250, overlap: int = 250) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need chunk size > 0 and 0 <= overlap < size")
    pieces = [p for p in _split(text.strip(), size, SEPARATORS) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) > size:
            chunks.append(cur.strip())
            tail = cur[-overlap:] if overlap else ""
            cur = (tail[tail.find(" ") + 1:] if " " in tail else tail) + p      # start the overlap at a word boundary
        else:
            cur += p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks
