CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT NOT NULL,              -- e.g. "EU GDP 2013/C 343/01"
    title         TEXT NOT NULL,
    version       TEXT,
    url           TEXT,
    path          TEXT NOT NULL UNIQUE,
    content_hash  TEXT NOT NULL,              -- skip re-ingest when unchanged
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_hash    TEXT NOT NULL,              -- re-embed only changed chunks
    section_path  TEXT NOT NULL,              -- "Chapter 9 > 9.2 Temperature control"
    kind          TEXT NOT NULL DEFAULT 'text', -- text | table
    page_start    INT NOT NULL,
    page_end      INT NOT NULL,
    text          TEXT NOT NULL,
    embedding     vector(384),
    tsv           tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', section_path), 'A') ||
                    setweight(to_tsvector('english', text), 'B')
                  ) STORED,
    UNIQUE (document_id, chunk_hash)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (document_id);

CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    trace_id    TEXT,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    rating      SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
    comment     TEXT,
    reviewed    BOOLEAN NOT NULL DEFAULT false,   -- reviewed items graduate to evals/golden.jsonl
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Long-term agent memory: durable facts about a user, recalled by similarity.
CREATE TABLE IF NOT EXISTS user_memory (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    fact        TEXT NOT NULL,
    embedding   vector(384),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, fact)
);
CREATE INDEX IF NOT EXISTS user_memory_user_idx ON user_memory (user_id);
