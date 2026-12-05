"""Answer generation with Claude, streamed token by token."""

from collections.abc import AsyncIterator
from typing import Protocol

import anthropic

from app.rag.store import SearchResult

SYSTEM_PROMPT = """You are a document assistant. Answer the user's question using only the numbered sources provided \
in the latest message.

- Cite every claim with the source number in square brackets, e.g. [1] or [2][3].
- If the sources don't contain the answer, say so plainly and suggest what document might help. Do not use outside knowledge \
to fill gaps.
- Be concise. Use short paragraphs or bullet points where they help."""


def format_context(results: list[SearchResult]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        loc = f", page {r.chunk.page}" if r.chunk.page else ""
        blocks.append(f'<source id="{i}" file="{r.chunk.source}{loc}">\n{r.chunk.text}\n</source>')
    return "\n\n".join(blocks)


def build_messages(question: str, results: list[SearchResult], history: list[dict]) -> list[dict]:
    context = format_context(results) if results else "(no relevant sources were found)"
    return [
        *history,
        {"role": "user", "content": f"<sources>\n{context}\n</sources>\n\nQuestion: {question}"},
    ]


class AnswerGenerator(Protocol):
    def stream_answer(self, question: str, results: list[SearchResult], history: list[dict]) -> AsyncIterator[str]: ...


class ClaudeAnswerGenerator:
    def __init__(self, model: str, effort: str, max_tokens: int):
        # Reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment.
        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens

    async def stream_answer(self, question: str, results: list[SearchResult], history: list[dict]) -> AsyncIterator[str]:
        async with self.client.beta.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=build_messages(question, results, history),
            output_config={"effort": self.effort},
            # If the model declines a request, the API retries it on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()

        if final.stop_reason == "refusal":
            yield "\n\n_The model declined to answer this question._"
        elif final.stop_reason == "max_tokens":
            yield "\n\n_(Answer cut off: reached the max_tokens limit.)_"
