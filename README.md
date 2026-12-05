# RAG Document Assistant (LLM + FastAPI)

![CI](../../actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LLM](https://img.shields.io/badge/LLM-Claude-d97757)

Upload PDFs, text or Markdown files and ask questions about them. The app finds
the most relevant passages with **hybrid search** (embeddings + BM25), sends
them to **Claude**, and **streams** back an answer that cites its sources
(`[1]`, `[2]`, …). You can open each source in the UI to check the answer.

I built the retrieval pipeline from scratch (chunking, vector index, BM25,
rank fusion) instead of using LangChain, so every step is visible and tested.

## How it works

```
             ┌──────────── ingest ────────────┐
 PDF/TXT/MD ─► extract text ─► chunk (800 chars, 150 overlap) ─► embed (BGE-small, local) ─► index (NumPy + JSON on disk)
                                                                                                  │
 question ──► embed ─► dense search (cosine) ─┐                                                   │
          └─► BM25 keyword search ────────────┴─► Reciprocal Rank Fusion ─► top-k chunks ◄────────┘
                                                                     │
                                       Claude (streaming, cites sources) ─► Server-Sent Events ─► chat UI
```

- **Chunking** (`app/rag/chunking.py`): a recursive splitter that prefers paragraph, then line, then sentence boundaries, with overlap between chunks.
- **Embeddings** (`app/rag/embeddings.py`): `BAAI/bge-small-en-v1.5` through [fastembed](https://github.com/qdrant/fastembed) (ONNX, CPU-only, no API key). There is also a dependency-free hashing embedder for tests and offline use.
- **Hybrid retrieval** (`app/rag/store.py`): dense cosine similarity finds passages with similar meaning, BM25 catches exact terms like error codes and names, and Reciprocal Rank Fusion merges the two rankings without score tuning.
- **Generation** (`app/rag/llm.py`): Claude (`claude-opus-5-5`) with a grounding prompt. It answers only from the sources, cites them, and says when the answer isn't in them. Responses stream token by token, and the stop reason is checked (refusals, truncation). A server-side fallback is enabled in case the model declines.
- **API** (`app/main.py`): FastAPI with upload, list, delete, a retrieval-only `/api/search` for debugging, and `/api/chat` streaming over SSE with chat history.
- **UI** (`app/static/index.html`): a single HTML page with drag-and-drop upload, streaming answers and expandable sources.

## Tech stack

Python 3.12 · FastAPI · Anthropic Claude API · fastembed (BGE embeddings) · NumPy · BM25 · pypdf · Server-Sent Events · pytest · Docker

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then add your ANTHROPIC_API_KEY
uvicorn app.main:app --reload
```

Open **http://localhost:8000**, drop in the files from `sample_docs/`, and ask questions like:

- *"How many vacation days do I get, and can I carry them over?"*
- *"What does error E1042 mean?"*
- *"Can I get a refund on a monthly plan?"*

With Docker:

```bash
ANTHROPIC_API_KEY=sk-ant-... docker compose up --build
```

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/documents` | Upload a file (multipart `file`) to chunk, embed and index it |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/{doc_id}` | Remove a document from the index |
| POST | `/api/search` | `{"query", "top_k"}`: retrieval only, returns scored chunks |
| POST | `/api/chat` | `{"question", "history"}`: SSE stream of `sources`, then `token`, then `done` |

```bash
curl -F "file=@sample_docs/product_faq.md" localhost:8000/api/documents
curl -N -X POST localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

## Configuration

Set these as environment variables or in `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | Claude API key |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Model used for answers |
| `EFFORT` | `medium` | Claude effort level (`low` … `max`) |
| `EMBEDDER` | `fastembed` | `fastembed` or `hashing` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunking parameters (characters) |
| `TOP_K` | `5` | Chunks passed to the model |

## Tests

```bash
pytest
```

The tests run offline. A fake generator replaces Claude, and a mock HTTP
transport checks the exact request the app would send to the Anthropic API.
They cover chunking, hybrid ranking, persistence, uploads, the SSE event
format and prompt construction.

## Ideas for next steps

- Re-rank retrieved chunks with a cross-encoder
- Swap the NumPy index for pgvector or Qdrant to handle millions of chunks
- Add an evaluation set to measure retrieval hit rate and answer faithfulness
