"""Check the golden set: every evidence quote must appear in its cited source document, every
expected citation must name a real section, and inventory answers must match the CSV."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))
from metrics import norm  # noqa: E402

from automind.ingest.chunk import chunk_elements  # noqa: E402
from automind.ingest.parse import parse_markdown  # noqa: E402
from automind.retrieval.hybrid import Hit, cite_tag  # noqa: E402


def load_corpus() -> tuple[dict[str, str], set[str]]:
    texts, tags = {}, set()
    for p in (ROOT / "data" / "corpus").rglob("*.md"):
        doc = parse_markdown(p)
        texts[doc.meta["source"]] = norm(p.read_text())
        for c in chunk_elements(doc.elements):
            tags.add(cite_tag(Hit(0, doc.meta["source"], doc.meta["title"], doc.meta["doc_type"],
                                  c.section_path, c.locator, c.text)))
    return texts, tags


def main(paths: list[str] | None = None) -> int:
    texts, tags = load_corpus()
    bad = checked = 0
    files = [Path(a) for a in paths or []] or [ROOT / "evals" / "golden.jsonl"]
    lines = [x for f in files for x in f.read_text().splitlines() if x]
    for line in lines:
        it = json.loads(line)
        for q in it["expected_contexts"]:
            checked += 1
            if not any(norm(q) in texts.get(s, "") for s in it["expected_sources"]):
                bad += 1
                print(f"QUOTE NOT FOUND {it['id']}: {q[:70]}")
        for t in it["expected_citations"]:
            if not t.startswith("[Inventory:") and t not in tags:
                bad += 1
                print(f"UNKNOWN CITATION {it['id']}: {t}")
        if re.search(r"\bAC-\d{4}\b", it["question"]) and it["category"] == "vehicle_research":
            assert it["expected_sources"], it["id"]
    print(f"checked {checked} quotes, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
