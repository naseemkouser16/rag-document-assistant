import pytest

from app.rag.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.", 100, 10) == ["Hello world."]


def test_empty_text():
    assert chunk_text("   \n  ", 100, 10) == []


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} has some words in it." for i in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # consecutive chunks share text
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.split()[0] in a


def test_prefers_paragraph_boundaries():
    text = ("A" * 50 + "\n\n") * 3
    chunks = chunk_text(text, chunk_size=60, overlap=0)
    assert chunks == ["A" * 50] * 3


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("x", 10, 10)
