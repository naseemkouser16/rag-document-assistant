import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from app.config import get_settings
from app.rag.chunking import chunk_text
from app.rag.embeddings import build_embedder
from app.rag.llm import ClaudeAnswerGenerator
from app.rag.loaders import load_document
from app.rag.store import SearchResult, VectorStore
from app.schemas import ChatRequest, DocumentOut, SearchRequest, Source

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    # Tests (or other callers) may set these up front; otherwise build the real ones.
    if not hasattr(app.state, "store"):
        embedder = build_embedder(settings.embedder, settings.embedding_model)
        app.state.store = VectorStore(embedder, path=settings.data_dir / "index")
    if not hasattr(app.state, "generator"):
        app.state.generator = ClaudeAnswerGenerator(settings.anthropic_model, settings.effort, settings.max_tokens)
    yield


app = FastAPI(
    title="RAG Document Assistant",
    version="1.0.0",
    description="Upload documents and ask questions about them. Answers come from Claude and cite their sources.",
    lifespan=lifespan,
)


def _sources(results: list[SearchResult]) -> list[Source]:
    return [
        Source(id=i, source=r.chunk.source, page=r.chunk.page, score=round(r.score, 4), text=r.chunk.text)
        for i, r in enumerate(results, start=1)
    ]


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/api/documents", response_model=DocumentOut, status_code=201)
async def upload_document(file: UploadFile, request: Request) -> DocumentOut:
    settings = get_settings()
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    try:
        pages = load_document(file.filename or "upload.txt", data)
    except ValueError as e:
        raise HTTPException(415, str(e)) from e

    items = [(chunk, page.page) for page in pages for chunk in chunk_text(page.text, settings.chunk_size, settings.chunk_overlap)]
    if not items:
        raise HTTPException(422, "No text could be extracted from this file (is it a scanned PDF?)")

    doc_id = uuid.uuid4().hex[:12]
    count = request.app.state.store.add(doc_id, file.filename or "upload", items)
    return DocumentOut(doc_id=doc_id, source=file.filename or "upload", chunks=count)


@app.get("/api/documents", response_model=list[DocumentOut])
async def list_documents(request: Request) -> list[dict]:
    return request.app.state.store.documents()


@app.delete("/api/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: str, request: Request) -> None:
    if request.app.state.store.delete_document(doc_id) == 0:
        raise HTTPException(404, "Document not found")


@app.post("/api/search", response_model=list[Source])
async def search(body: SearchRequest, request: Request) -> list[Source]:
    """Retrieval only, without calling the LLM. Handy for checking what the model will see."""
    return _sources(request.app.state.store.search(body.query, body.top_k))


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request) -> StreamingResponse:
    """Stream an answer as Server-Sent Events.

    Events: `sources` (once, the retrieved chunks), `token` (many), then `done` or `error`.
    """
    store: VectorStore = request.app.state.store
    results = store.search(body.question, body.top_k or get_settings().top_k)
    history = [t.model_dump() for t in body.history]

    def sse(event: str, data) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    async def event_stream():
        yield sse("sources", [s.model_dump() for s in _sources(results)])
        try:
            async for token in request.app.state.generator.stream_answer(body.question, results, history):
                yield sse("token", token)
        except anthropic.AuthenticationError:
            yield sse("error", "Anthropic credentials are missing or invalid. Set ANTHROPIC_API_KEY.")
            return
        except anthropic.RateLimitError:
            yield sse("error", "Rate limited by the Anthropic API. Try again shortly.")
            return
        except anthropic.APIStatusError as e:
            yield sse("error", f"Anthropic API error ({e.status_code}).")
            return
        except anthropic.APIConnectionError:
            yield sse("error", "Could not reach the Anthropic API.")
            return
        yield sse("done", None)

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
