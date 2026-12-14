CREATE EXTENSION IF NOT EXISTS vector;

-- ---------- Unstructured: documents for RAG ----------
CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT NOT NULL UNIQUE,       -- stable id, e.g. "warranty_policy", "specs_toyota_rav4"
    title         TEXT NOT NULL,
    doc_type      TEXT NOT NULL,              -- manual | spec | warranty | pricing_policy | review | inspection | vehicle_history
    model_key     TEXT,                       -- e.g. "toyota_rav4" (NULL for dealership-wide policies)
    stock_id      TEXT,                       -- e.g. "AC-1042" for inspection / history reports
    path          TEXT NOT NULL,
    content_hash  TEXT NOT NULL,              -- skip re-ingest when unchanged
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Parent-child ("small-to-big"): chunks are what search matches, a section is what the LLM reads.
-- A short document is one section; a long one is split by top-level heading (ingest/chunk.py).
CREATE TABLE IF NOT EXISTS sections (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_path  TEXT NOT NULL,
    locator       TEXT NOT NULL,
    text          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sections_doc_idx ON sections (document_id);

CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    section_id    BIGINT REFERENCES sections(id) ON DELETE SET NULL,  -- NULL for fixed chunks
    chunk_hash    TEXT NOT NULL,              -- re-embed only changed chunks
    section_path  TEXT NOT NULL,              -- "AutoCorp Used Vehicle Warranty Policy > 3. Powertrain coverage"
    locator       TEXT NOT NULL,              -- "§ 3. Powertrain coverage" or "p. 41" for PDFs
    kind          TEXT NOT NULL DEFAULT 'text',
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
-- Databases created before sections existed: add the link (ingest backfills it).
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_id BIGINT REFERENCES sections(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS chunks_section_idx ON chunks (section_id);
CREATE INDEX IF NOT EXISTS documents_type_idx ON documents (doc_type, model_key);

-- ---------- Structured: inventory and reviews for SQL ----------
CREATE TABLE IF NOT EXISTS vehicles (
    stock_id           TEXT PRIMARY KEY,
    vin                TEXT NOT NULL UNIQUE,
    year               INT NOT NULL,
    make               TEXT NOT NULL,
    model              TEXT NOT NULL,
    trim               TEXT NOT NULL,
    model_key          TEXT NOT NULL,
    body_type          TEXT NOT NULL,        -- SUV | Sedan | Truck | Wagon
    drivetrain         TEXT NOT NULL,        -- FWD | AWD | 4WD | RWD
    fuel_type          TEXT NOT NULL,        -- Gasoline | Hybrid
    engine             TEXT NOT NULL,
    transmission       TEXT NOT NULL,
    mpg_city           INT NOT NULL,
    mpg_hwy            INT NOT NULL,
    mileage            INT NOT NULL,
    exterior_color     TEXT NOT NULL,
    list_price         NUMERIC(10, 2) NOT NULL,
    days_in_stock      INT NOT NULL,
    status             TEXT NOT NULL,        -- available | reserved | sold
    location           TEXT NOT NULL,
    title_status       TEXT NOT NULL,        -- Clean | Rebuilt
    structural_damage  BOOLEAN NOT NULL,
    warranty_tier      TEXT NOT NULL         -- Certified | Standard | As-Is
);
CREATE INDEX IF NOT EXISTS vehicles_search_idx ON vehicles (status, body_type, drivetrain, list_price);

CREATE TABLE IF NOT EXISTS reviews (
    review_id           TEXT PRIMARY KEY,
    model_key           TEXT NOT NULL,
    make                TEXT NOT NULL,
    model               TEXT NOT NULL,
    year                INT NOT NULL,
    rating              INT NOT NULL CHECK (rating BETWEEN 1 AND 5),
    complaint_category  TEXT NOT NULL,       -- "none" when the review has no complaint
    text                TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_model_idx ON reviews (model_key);

-- Read-only role used by the SQL agent tools (defense in depth on top of parameterized queries).
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'automind_reader') THEN
    CREATE ROLE automind_reader NOLOGIN;
  END IF;
END $$;
GRANT SELECT ON vehicles, reviews TO automind_reader;

-- ---------- Feedback and memory ----------
CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    run_id      TEXT,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    rating      SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
    comment     TEXT,
    reviewed    BOOLEAN NOT NULL DEFAULT false,   -- reviewed items graduate to evals/golden.jsonl
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_memory (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    fact        TEXT NOT NULL,
    embedding   vector(384),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, fact)
);
CREATE INDEX IF NOT EXISTS user_memory_user_idx ON user_memory (user_id);

-- ---------- AgentOps: execution traces ----------
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id              TEXT PRIMARY KEY,
    endpoint            TEXT NOT NULL,           -- ask | agent | eval
    user_id             TEXT,
    thread_id           TEXT,
    question            TEXT NOT NULL,
    intent              TEXT,
    route               TEXT,
    status              TEXT NOT NULL,           -- ok | error | abstained | refused
    error               TEXT,
    answer              TEXT,
    latency_ms          DOUBLE PRECISION NOT NULL,
    retrieval_ms        DOUBLE PRECISION NOT NULL DEFAULT 0,
    llm_calls           INT NOT NULL DEFAULT 0,
    tool_calls          INT NOT NULL DEFAULT 0,
    input_tokens        INT NOT NULL DEFAULT 0,
    output_tokens       INT NOT NULL DEFAULT 0,
    cost_usd            NUMERIC(12, 6) NOT NULL DEFAULT 0,
    prompt_version      TEXT,
    app_version         TEXT,                    -- MLflow LoggedModel name, e.g. automind-1a2b3c4d
    started_at          TIMESTAMPTZ NOT NULL,
    ended_at            TIMESTAMPTZ NOT NULL
);
-- Databases created before app versions existed
ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS app_version TEXT;

CREATE INDEX IF NOT EXISTS agent_runs_time_idx ON agent_runs (started_at DESC);
CREATE INDEX IF NOT EXISTS agent_runs_status_idx ON agent_runs (status, started_at DESC);

CREATE TABLE IF NOT EXISTS agent_spans (
    span_id        TEXT PRIMARY KEY,
    run_id         TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
    parent_id      TEXT,
    name           TEXT NOT NULL,                -- node / tool / llm name
    kind           TEXT NOT NULL,                -- node | tool | llm | retrieval | sql
    status         TEXT NOT NULL,                -- ok | error
    error          TEXT,
    latency_ms     DOUBLE PRECISION NOT NULL,
    input_tokens   INT NOT NULL DEFAULT 0,
    output_tokens  INT NOT NULL DEFAULT 0,
    cost_usd       NUMERIC(12, 6) NOT NULL DEFAULT 0,
    attributes     JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_at     TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS agent_spans_run_idx ON agent_spans (run_id);

-- ---------- Access control: API keys (automind/auth.py) ----------
-- Only a SHA-256 of each key is stored; the key itself is shown once, when it is created.
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash    TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    role        TEXT NOT NULL,              -- admin | staff | customer (config.role_doc_types)
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at  TIMESTAMPTZ
);

-- ---------- Answer cache: exact and semantic (automind/cache.py) ----------
-- scope = app version + endpoint + role, so a new prompt/config or a different role never
-- reuses an answer. Ingest clears the table when any document changes.
CREATE TABLE IF NOT EXISTS answer_cache (
    id          BIGSERIAL PRIMARY KEY,
    cache_key   TEXT NOT NULL UNIQUE,       -- sha256(scope + normalized question)
    scope       TEXT NOT NULL,
    question    TEXT NOT NULL,
    entities    TEXT[] NOT NULL,            -- models, stock numbers, numbers: must match exactly
    embedding   vector(384),
    response    JSONB NOT NULL,
    hits        INT NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS answer_cache_embedding_idx ON answer_cache
    USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS answer_cache_scope_idx ON answer_cache (scope, created_at);
