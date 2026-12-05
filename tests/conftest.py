from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rag.embeddings import HashingEmbedder
from app.rag.store import VectorStore

SAMPLES = Path(__file__).parent.parent / "sample_docs"


class FakeGenerator:
    """Stands in for Claude so tests run offline and for free."""

    def __init__(self):
        self.calls = []

    async def stream_answer(self, question, results, history):
        self.calls.append({"question": question, "results": results, "history": history})
        for word in ["Answer", " based", " on", " [1]."]:
            yield word


@pytest.fixture
def store(tmp_path):
    return VectorStore(HashingEmbedder(), path=tmp_path / "index")


@pytest.fixture
def generator():
    return FakeGenerator()


@pytest.fixture
def client(store, generator):
    app.state.store = store
    app.state.generator = generator
    with TestClient(app) as c:
        yield c
    del app.state.store, app.state.generator


@pytest.fixture
def loaded_client(client):
    for path in SAMPLES.glob("*.md"):
        with path.open("rb") as f:
            assert client.post("/api/documents", files={"file": (path.name, f, "text/markdown")}).status_code == 201
    return client
