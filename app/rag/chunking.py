"""Split text into overlapping chunks, preferring paragraph and sentence boundaries."""

import re

_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        pieces.extend(_split(piece, size, rest) if len(piece) > size else [piece])
    return pieces


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Recursive character splitter.

    Pieces are packed greedily up to `chunk_size`; each new chunk starts with the
    last `overlap` characters of the previous one so context isn't lost at edges.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []

    chunks: list[str] = []
    current = ""
    for piece in _split(text, chunk_size - overlap, _SEPARATORS):
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # start the overlap on a word boundary
            current = tail[tail.find(" ") + 1 :] if " " in tail else tail
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks
