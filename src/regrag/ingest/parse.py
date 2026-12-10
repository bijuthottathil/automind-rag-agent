"""Parse regulation PDFs into ordered elements with headings, tables and page numbers."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Element:
    kind: str          # "heading" | "text" | "table"
    text: str
    page: int
    level: int = 0     # heading depth, 0 for body


def parse_pdf(path: Path) -> list[Element]:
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
    return elements
