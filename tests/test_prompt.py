from app.rag.llm import build_messages
from app.rag.store import Chunk, SearchResult


def test_build_messages_numbers_sources_and_keeps_history():
    results = [
        SearchResult(Chunk("c1", "d", "faq.md", None, "Refunds within 14 days."), 0.1),
        SearchResult(Chunk("c2", "d", "guide.pdf", 7, "Export from Settings."), 0.05),
    ]
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    msgs = build_messages("Can I get a refund?", results, history)

    assert msgs[:2] == history
    last = msgs[-1]["content"]
    assert '<source id="1" file="faq.md">' in last
    assert '<source id="2" file="guide.pdf, page 7">' in last
    assert last.endswith("Question: Can I get a refund?")


def test_build_messages_without_results():
    assert "(no relevant sources were found)" in build_messages("q", [], [])[0]["content"]
