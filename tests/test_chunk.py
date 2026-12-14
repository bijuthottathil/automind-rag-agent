from automind.ingest.chunk import build_parents, chunk_elements, chunk_fixed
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


def _doc(sections: dict[str, str]) -> list[Element]:
    els = [Element("heading", "Doc", level=1)]
    for head, body in sections.items():
        els += [Element("heading", head, level=2), Element("text", body)]
    return els


def test_short_document_is_one_parent():
    chunks = chunk_elements(_doc({"1. Brakes": "Pads 7 mm.", "2. Tires": "Tread 8/32."}))
    parents = build_parents(chunks, max_chars=2500)
    assert len(parents) == 1 and parents[0].children == [0, 1]
    assert parents[0].section_path == "Doc"
    assert "## 1. Brakes\nPads 7 mm." in parents[0].text and "## 2. Tires" in parents[0].text


def test_long_document_groups_by_top_section_and_caps_size():
    els = [Element("heading", "Doc", level=1), Element("heading", "A", level=2),
           Element("heading", "A1", level=3), Element("text", "a" * 900),
           Element("heading", "A2", level=3), Element("text", "b" * 900),
           Element("heading", "B", level=2), Element("text", "c" * 900)]
    parents = build_parents(chunk_elements(els), max_chars=1000)
    # A's two subsections exceed the cap, so A splits into two runs; B is its own parent
    assert [p.section_path for p in parents] == ["Doc > A", "Doc > A", "Doc > B"]
    assert [p.children for p in parents] == [[0], [1], [2]]
    assert all(p.locator.startswith("§") for p in parents)


def test_every_chunk_has_exactly_one_parent():
    chunks = chunk_elements(_doc({f"{i}. S": "x" * 400 for i in range(10)}))
    parents = build_parents(chunks, max_chars=1000)
    assert sorted(i for p in parents for i in p.children) == list(range(len(chunks)))
