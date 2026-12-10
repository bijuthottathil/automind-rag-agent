"""Check every golden evidence quote really appears on the cited page of the source PDF.

Run after `make corpus`. Items whose PDF is missing (e.g. manual downloads) are skipped.
"""
import json
import re
import sys
from pathlib import Path

import yaml
from pypdf import PdfReader

ROOT = Path(__file__).parents[1]


def norm(s: str) -> str:
    for a, b in [("ﬁ", "fi"), ("ﬂ", "fl"), ("’", "'"), ("–", "-"), ("−", "-"), ("º", "°")]:
        s = s.replace(a, b)
    return re.sub(r"\s+", "", s.lower())


def main() -> int:
    sources = yaml.safe_load((ROOT / "data" / "sources.yaml").read_text())
    files = {s["source"]: ROOT / "data" / "raw" /
             (re.sub(r"[^A-Za-z0-9]+", "_", s["source"]).strip("_") + ".pdf") for s in sources}
    cache: dict[str, list[str]] = {}
    bad = checked = skipped = 0
    for line in (ROOT / "evals" / "golden.jsonl").read_text().splitlines():
        item = json.loads(line)
        for ref in item["expected_refs"]:
            path = files.get(ref["source"])
            if not path or not path.exists():
                skipped += 1
                continue
            if ref["source"] not in cache:
                cache[ref["source"]] = [norm(p.extract_text() or "")
                                        for p in PdfReader(path).pages]
            pages = cache[ref["source"]]
            checked += 1
            page = ref["page"]
            ok = 0 < page <= len(pages) and norm(ref["evidence_quote"]) in pages[page - 1]
            if not ok:
                bad += 1
                print(f"MISMATCH {item['id']} {ref['source']} p.{ref['page']}: "
                      f"{ref['evidence_quote'][:60]}")
    print(f"checked {checked} refs, {bad} mismatches, {skipped} skipped (PDF not downloaded)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
