"""Section-aware chunking: split on headings, keep tables whole, carry section path and a
locator ("§ 3. Powertrain coverage" for markdown, "p. 41" for PDFs) used in citations."""
import hashlib
from dataclasses import dataclass

from automind.ingest.parse import Element


@dataclass
class Chunk:
    section_path: str
    locator: str
    kind: str
    text: str
    page_start: int = 0
    page_end: int = 0

    @property
    def hash(self) -> str:
        return hashlib.sha256(f"{self.section_path}\n{self.text}".encode()).hexdigest()


def _locator(path: list[str], pages: list[int]) -> str:
    real = [p for p in pages if p]
    if real:
        lo, hi = min(real), max(real)
        return f"p. {lo}" if lo == hi else f"pp. {lo}-{hi}"
    return f"§ {path[-1]}" if len(path) > 1 else "§ Overview"


def chunk_elements(elements: list[Element], max_chars: int = 1500) -> list[Chunk]:
    chunks: list[Chunk] = []
    path: list[str] = []
    buf: list[str] = []
    pages: list[int] = []

    def emit(kind: str, text: str, pg: list[int]) -> None:
        real = [p for p in pg if p] or [0]
        chunks.append(Chunk(" > ".join(path) or "Preamble", _locator(path, pg), kind, text,
                            min(real), max(real)))

    def flush() -> None:
        if buf:
            emit("text", "\n".join(buf), pages)
            buf.clear()
            pages.clear()

    for el in elements:
        if el.kind == "heading":
            flush()
            depth = max(el.level, 1)
            path[:] = path[: depth - 1] + [el.text.strip()]
        elif el.kind == "table":
            # Keep the lead-in sentence with its table so "Prices:" travels with the rows.
            lead = buf.pop() if buf and len(buf[-1]) < 200 else ""
            flush()
            emit("table", f"{lead}\n{el.text}".strip(), [el.page])
        else:
            if sum(len(b) for b in buf) + len(el.text) > max_chars:
                flush()
            buf.append(el.text)
            pages.append(el.page)
    flush()
    return chunks


def chunk_fixed(elements: list[Element], size: int = 600) -> list[Chunk]:
    """Naive baseline: fixed-size character windows that ignore headings and tables.
    Kept only for the experiment ladder, to measure what section-aware chunking buys."""
    text = "\n".join(e.text for e in elements)
    return [Chunk("Document", "§ Overview", "text", text[i:i + size])
            for i in range(0, len(text), size) if text[i:i + size].strip()]
