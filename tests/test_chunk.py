from automind.ingest.chunk import chunk_elements, chunk_fixed
from automind.ingest.parse import Element, parse_markdown


def test_headings_build_section_path_and_locator():
    els = [Element("heading", "Warranty Policy", level=1),
           Element("heading", "3. Powertrain coverage", level=2),
           Element("text", "Transmission repairs are covered."),
           Element("text", "Prices:"),
           Element("table", "| Plan | Price |\n|---|---|\n| Gold | $1,995 |")]
    chunks = chunk_elements(els)
    assert chunks[0].section_path == "Warranty Policy > 3. Powertrain coverage"
    assert chunks[0].locator == "§ 3. Powertrain coverage"
    assert chunks[1].kind == "table" and chunks[1].text.startswith("Prices:")


def test_pdf_pages_become_page_locators():
    els = [Element("heading", "Maintenance", page=40, level=1),
           Element("text", "Change oil.", page=41), Element("text", "Rotate tires.", page=42)]
    assert chunk_elements(els)[0].locator == "pp. 41-42"


def test_chunk_hash_changes_with_text():
    a = chunk_elements([Element("text", "alpha")])[0]
    b = chunk_elements([Element("text", "beta")])[0]
    assert a.hash != b.hash


def test_fixed_chunks_ignore_structure():
    els = [Element("heading", "T", level=1), Element("text", "x" * 1300)]
    chunks = chunk_fixed(els, size=600)
    assert len(chunks) == 3 and all(c.section_path == "Document" for c in chunks)


def test_markdown_front_matter(tmp_path):
    p = tmp_path / "doc.md"
    p.write_text('---\nsource: "warranty_policy"\ndoc_type: "warranty"\ntitle: "W"\n---\n'
                 "# W\n\n## 1. Tiers\n\nText here.\n")
    doc = parse_markdown(p)
    assert doc.meta["source"] == "warranty_policy" and doc.meta["doc_type"] == "warranty"
    assert [e.kind for e in doc.elements] == ["heading", "heading", "text"]
