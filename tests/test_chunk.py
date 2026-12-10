from regrag.ingest.chunk import chunk_elements
from regrag.ingest.parse import Element


def test_headings_build_section_path_and_tables_stay_whole():
    els = [
        Element("heading", "Chapter 9 Transportation", 40, level=1),
        Element("heading", "9.2 Temperature control", 41, level=2),
        Element("text", "Shipments must be kept within the labelled range.", 41),
        Element("table", "| Class | Range |\n|---|---|\n| Cold | 2-8 C |", 42),
    ]
    chunks = chunk_elements(els)
    assert chunks[0].section_path == "Chapter 9 Transportation > 9.2 Temperature control"
    assert chunks[0].page_start == 41
    assert chunks[1].kind == "table" and "2-8 C" in chunks[1].text


def test_chunk_hash_changes_with_text():
    a = chunk_elements([Element("text", "alpha", 1)])[0]
    b = chunk_elements([Element("text", "beta", 1)])[0]
    assert a.hash != b.hash
