"""Clause-aware chunking: split on headings, keep tables whole, carry section path and pages."""
import hashlib
from dataclasses import dataclass

from regrag.ingest.parse import Element


@dataclass
class Chunk:
    section_path: str
    kind: str
    page_start: int
    page_end: int
    text: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(f"{self.section_path}\n{self.text}".encode()).hexdigest()


def chunk_elements(elements: list[Element], max_chars: int = 1800) -> list[Chunk]:
    chunks: list[Chunk] = []
    path: list[str] = []
    buf: list[str] = []
    pages: list[int] = []

    def flush() -> None:
        if buf:
            chunks.append(Chunk(" > ".join(path) or "Preamble", "text", min(pages), max(pages),
                                "\n".join(buf)))
            buf.clear()
            pages.clear()

    for el in elements:
        if el.kind == "heading":
            flush()
            depth = max(el.level, 1)
            path[:] = path[: depth - 1] + [el.text.strip()]
        elif el.kind == "table":
            flush()
            chunks.append(Chunk(" > ".join(path) or "Preamble", "table", el.page, el.page, el.text))
        else:
            if sum(len(b) for b in buf) + len(el.text) > max_chars:
                flush()
            buf.append(el.text)
            pages.append(el.page)
    flush()
    return chunks
