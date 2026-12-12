"""Parse documents into ordered elements (headings, text, tables) plus metadata.

- Markdown (data/corpus/**): YAML front matter gives source id, title, doc_type, model_key and
  stock_id; headings drive section paths.
- PDF (data/raw/*.pdf, e.g. a manufacturer's owner's manual): Docling keeps headings, tables and
  page numbers. Metadata comes from data/sources.yaml.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Element:
    kind: str          # "heading" | "text" | "table"
    text: str
    page: int = 0      # 0 for markdown
    level: int = 0     # heading depth, 0 for body


@dataclass
class ParsedDoc:
    meta: dict
    elements: list[Element] = field(default_factory=list)


FRONT_RX = re.compile(r"^---\n(.*?)\n---\n", re.S)
HEADING_RX = re.compile(r"^(#{1,6})\s+(.*)$")


def parse_markdown(path: Path) -> ParsedDoc:
    raw = path.read_text()
    meta: dict = {}
    m = FRONT_RX.match(raw)
    if m:
        meta = yaml.safe_load(m.group(1)) or {}
        raw = raw[m.end():]
    meta.setdefault("source", path.stem)
    meta.setdefault("title", path.stem.replace("_", " ").title())
    meta.setdefault("doc_type", "manual")

    elements: list[Element] = []
    para: list[str] = []
    table: list[str] = []

    def flush_para() -> None:
        if para:
            elements.append(Element("text", " ".join(para).strip()))
            para.clear()

    def flush_table() -> None:
        if table:
            elements.append(Element("table", "\n".join(table)))
            table.clear()

    for line in raw.splitlines():
        s = line.rstrip()
        h = HEADING_RX.match(s)
        if h:
            flush_para()
            flush_table()
            elements.append(Element("heading", h.group(2).strip(), level=len(h.group(1))))
        elif s.startswith("|"):
            flush_para()
            table.append(s)
        elif not s.strip():
            flush_para()
            flush_table()
        elif s.lstrip().startswith(("- ", "* ")) or re.match(r"^\s*\d+\.\s", s):
            flush_para()
            flush_table()
            elements.append(Element("text", s.strip()))
        else:
            flush_table()
            para.append(s.strip())
    flush_para()
    flush_table()
    return ParsedDoc(meta, elements)


def parse_pdf(path: Path, meta: dict) -> ParsedDoc:
    """Use Docling to keep layout: headings drive section paths, tables stay whole."""
    from docling.document_converter import DocumentConverter

    doc = DocumentConverter().convert(str(path)).document
    elements: list[Element] = []
    for item, level in doc.iterate_items():
        label = str(getattr(item, "label", "")).lower()
        page = item.prov[0].page_no if getattr(item, "prov", None) else 0
        if "table" in label:
            elements.append(Element("table", item.export_to_markdown(doc), page))
        elif "header" in label or "title" in label:
            elements.append(Element("heading", item.text, page, level=level))
        elif getattr(item, "text", "").strip():
            elements.append(Element("text", item.text, page))
    return ParsedDoc({"source": path.stem, "title": path.stem, "doc_type": "manual", **meta},
                     elements)
