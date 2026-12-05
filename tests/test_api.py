import json


def _events(body: str) -> list[tuple[str, object]]:
    out = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_upload_and_list(loaded_client):
    docs = loaded_client.get("/api/documents").json()
    assert {d["source"] for d in docs} == {"acme_employee_handbook.md", "product_faq.md"}
    assert all(d["chunks"] > 0 for d in docs)


def test_rejects_unsupported_file(client):
    resp = client.post("/api/documents", files={"file": ("image.png", b"\x89PNG", "image/png")})
    assert resp.status_code == 415


def test_rejects_empty_file(client):
    assert client.post("/api/documents", files={"file": ("empty.txt", b"   ", "text/plain")}).status_code == 422


def test_search_finds_the_right_document(loaded_client):
    results = loaded_client.post("/api/search", json={"query": "refund policy for annual subscriptions", "top_k": 3}).json()
    assert results[0]["source"] == "product_faq.md"
    assert "14 days" in results[0]["text"]

    results = loaded_client.post("/api/search", json={"query": "how many days of paid annual leave", "top_k": 3}).json()
    assert results[0]["source"] == "acme_employee_handbook.md"


def test_chat_streams_sources_then_tokens(loaded_client, generator):
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    resp = loaded_client.post("/api/chat", json={"question": "What does error E1042 mean?", "history": history})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _events(resp.text)
    assert events[0][0] == "sources"
    assert events[0][1][0]["source"] == "product_faq.md"
    assert "".join(d for e, d in events if e == "token") == "Answer based on [1]."
    assert events[-1] == ("done", None)

    call = generator.calls[0]
    assert call["history"] == history
    assert "E1042" in call["results"][0].chunk.text


def test_delete_document(loaded_client):
    doc_id = loaded_client.get("/api/documents").json()[0]["doc_id"]
    assert loaded_client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert loaded_client.delete(f"/api/documents/{doc_id}").status_code == 404


def test_index_page(client):
    assert "RAG Document Assistant" in client.get("/").text
