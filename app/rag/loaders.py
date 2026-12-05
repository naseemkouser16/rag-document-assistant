"""Turn uploaded files into plain text, page by page."""

import io
from dataclasses import dataclass

from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md"}


@dataclass
class Page:
    text: str
    page: int | None  # 1-based page number for PDFs, None for plain text


def load_document(filename: str, data: bytes) -> list[Page]:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED))}")
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [Page(text=p.extract_text() or "", page=i) for i, p in enumerate(reader.pages, start=1)]
    return [Page(text=data.decode("utf-8", errors="replace"), page=None)]
