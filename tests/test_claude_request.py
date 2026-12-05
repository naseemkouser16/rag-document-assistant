"""Checks the request sent to the Anthropic API, without making a network call."""

import json

import anthropic
import httpx2 as httpx
import pytest

from app.rag.llm import SYSTEM_PROMPT, ClaudeAnswerGenerator
from app.rag.store import Chunk, SearchResult

SSE = (
    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
    '"model":"claude-opus-5-5","content":[],"stop_reason":null,"stop_sequence":null,'
    '"usage":{"input_tokens":10,"output_tokens":0}}}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Refunds '
    'are allowed [1]."}}\n\n'
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},'
    '"usage":{"output_tokens":6}}\n\n'
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


@pytest.mark.anyio
async def test_claude_request_shape():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["beta"] = request.headers.get("anthropic-beta")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=SSE.encode())

    gen = ClaudeAnswerGenerator("claude-opus-5-5", "medium", 16000)
    gen.client = anthropic.AsyncAnthropic(api_key="test", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    results = [SearchResult(Chunk("c", "d", "faq.md", None, "Refunds within 14 days."), 1.0)]
    text = "".join([t async for t in gen.stream_answer("Refunds?", results, [])])

    assert text == "Refunds are allowed [1]."
    body = captured["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["system"] == SYSTEM_PROMPT
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default"
    assert body["stream"] is True
    assert "server-side-fallback-2026-07-01" in captured["beta"]
    assert "Refunds within 14 days." in body["messages"][-1]["content"]


@pytest.fixture
def anyio_backend():
    return "asyncio"
