from app.rag.embeddings import HashingEmbedder
from app.rag.store import VectorStore


def _store(tmp_path=None):
    s = VectorStore(HashingEmbedder(), path=tmp_path)
    s.add("d1", "pets.md", [("Cats are independent animals that sleep a lot.", None), ("Dogs need daily walks.", None)])
    s.add("d2", "billing.md", [("Error code E1042 means the sync payload was too large.", 3)])
    return s


def test_hybrid_search_ranks_relevant_chunk_first():
    s = _store()
    assert s.search("what does E1042 mean?", top_k=1)[0].chunk.source == "billing.md"
    assert "walks" in s.search("how often should dogs be walked", top_k=1)[0].chunk.text


def test_delete_document():
    s = _store()
    assert s.delete_document("d1") == 2
    assert [d["doc_id"] for d in s.documents()] == ["d2"]
    assert s.vectors.shape[0] == 1
    assert s.delete_document("missing") == 0


def test_persistence_roundtrip(tmp_path):
    _store(tmp_path)
    reloaded = VectorStore(HashingEmbedder(), path=tmp_path)
    assert len(reloaded.chunks) == 3
    assert reloaded.search("E1042", top_k=1)[0].chunk.page == 3


def test_empty_store_returns_nothing():
    assert VectorStore(HashingEmbedder()).search("anything") == []
