"""Document pipeline: parse -> chunk -> hash -> embed -> Postgres (pgvector + full-text).

Incremental: unchanged files are skipped by SHA-256, and within a changed file only new chunks
are embedded. Usage:

    python -m automind.ingest.pipeline            # data/corpus/**/*.md and data/raw/*.pdf
"""
import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import yaml

from automind.config import get_settings
from automind.db import connection
from automind.ingest.chunk import chunk_elements, chunk_fixed
from automind.ingest.parse import ParsedDoc, parse_markdown, parse_pdf

ROOT = Path(__file__).parents[3]
SOURCES = ROOT / "data" / "sources.yaml"


@lru_cache
def pdf_meta() -> dict[str, dict]:
    """data/sources.yaml maps a PDF's file stem to its source id, title and doc_type."""
    items = yaml.safe_load(SOURCES.read_text()) if SOURCES.exists() else None
    return {i["file"]: i for i in (items or [])}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(path: Path) -> ParsedDoc:
    if path.suffix == ".pdf":
        return parse_pdf(path, pdf_meta().get(path.stem, {}))
    return parse_markdown(path)


def ingest_file(path: Path) -> str:
    from automind.retrieval.embed import embed_texts

    digest = file_hash(path)
    doc = parse(path)
    m = doc.meta
    with connection() as conn:
        row = conn.execute("SELECT id, content_hash FROM documents WHERE source = %s",
                           (m["source"],)).fetchone()
        if row and row[1] == digest:
            return "unchanged"
        fixed = get_settings().chunk_strategy == "fixed"
        chunks = chunk_fixed(doc.elements) if fixed else chunk_elements(doc.elements)
        if row:
            doc_id = row[0]
            conn.execute("UPDATE documents SET content_hash = %s, title = %s, path = %s, "
                         "ingested_at = now() WHERE id = %s",
                         (digest, m["title"], str(path), doc_id))
        else:
            doc_id = conn.execute(
                "INSERT INTO documents (source, title, doc_type, model_key, stock_id, path, "
                "content_hash) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (m["source"], m["title"], m["doc_type"], m.get("model_key"), m.get("stock_id"),
                 str(path), digest)).fetchone()[0]

        existing = {h for (h,) in conn.execute(
            "SELECT chunk_hash FROM chunks WHERE document_id = %s", (doc_id,))}
        wanted = {c.hash: c for c in chunks}
        stale = existing - wanted.keys()
        new = [c for h, c in wanted.items() if h not in existing]
        if stale:
            conn.execute("DELETE FROM chunks WHERE document_id = %s AND chunk_hash = ANY(%s)",
                         (doc_id, list(stale)))
        if new:
            vectors = embed_texts([c.text if fixed else f"{m['title']}\n{c.section_path}\n{c.text}"
                                   for c in new])
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, chunk_hash, section_path, locator, kind, "
                    "text, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    [(doc_id, c.hash, c.section_path, c.locator, c.kind, c.text, v)
                     for c, v in zip(new, vectors, strict=True)])
        conn.commit()
        return f"+{len(new)} -{len(stale)} chunks"


def discover(root: Path) -> list[Path]:
    return sorted(root.glob("data/corpus/**/*.md")) + sorted(root.glob("data/raw/*.pdf"))


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    for p in discover(root):
        print(f"{p.relative_to(root)}: {ingest_file(p)}")
