"""Incremental ingestion: skip unchanged documents, re-embed only new or changed chunks.

Usage: python -m regrag.ingest.pipeline data/raw
"""
import hashlib
import re
import sys
from functools import lru_cache
from pathlib import Path

import yaml

from regrag.db import connection
from regrag.ingest.chunk import chunk_elements
from regrag.ingest.parse import parse_pdf
from regrag.retrieval.embed import embed_texts

SOURCES = Path(__file__).parents[3] / "data" / "sources.yaml"


@lru_cache
def source_meta() -> dict[str, dict]:
    """Map a downloaded file's stem back to its source name, title and URL."""
    items = yaml.safe_load(SOURCES.read_text()) if SOURCES.exists() else []
    return {re.sub(r"[^A-Za-z0-9]+", "_", i["source"]).strip("_"): i for i in items}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest_file(path: Path) -> str:
    digest = file_hash(path)
    with connection() as conn:
        row = conn.execute("SELECT id, content_hash FROM documents WHERE path = %s",
                           (str(path),)).fetchone()
        if row and row[1] == digest:
            return "unchanged"

        chunks = chunk_elements(parse_pdf(path))
        if row:
            doc_id = row[0]
            conn.execute(
                "UPDATE documents SET content_hash = %s, ingested_at = now() WHERE id = %s",
                (digest, doc_id))
        else:
            meta = source_meta().get(path.stem, {})
            url = meta.get("url") if meta.get("url") != "TODO" else None
            doc_id = conn.execute(
                "INSERT INTO documents (source, title, url, path, content_hash) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (meta.get("source", path.stem), meta.get("title", path.stem), url, str(path),
                 digest)).fetchone()[0]

        existing = {h for (h,) in conn.execute(
            "SELECT chunk_hash FROM chunks WHERE document_id = %s", (doc_id,))}
        wanted = {c.hash: c for c in chunks}
        stale = existing - wanted.keys()
        new = [c for h, c in wanted.items() if h not in existing]

        if stale:
            conn.execute("DELETE FROM chunks WHERE document_id = %s AND chunk_hash = ANY(%s)",
                         (doc_id, list(stale)))
        if new:
            vectors = embed_texts([f"{c.section_path}\n{c.text}" for c in new])
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (document_id, chunk_hash, section_path, kind, page_start, "
                    "page_end, text, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    [(doc_id, c.hash, c.section_path, c.kind, c.page_start, c.page_end, c.text, v)
                     for c, v in zip(new, vectors, strict=True)])
        conn.commit()
        return f"+{len(new)} -{len(stale)} chunks"


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    for pdf in sorted(root.glob("*.pdf")):
        print(f"{pdf.name}: {ingest_file(pdf)}")
