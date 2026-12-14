"""Answer cache in Postgres: exact match, then (optionally) semantic match.

Scope. A cached answer is reused only within the same scope: app version (prompts, models and
retrieval settings, from automind.versioning) + endpoint + role. A prompt or config change, or a
caller with different document permissions, never sees another scope's answers. Ingest clears
the cache when any document changes (clear()), and entries expire after ANSWER_CACHE_TTL_HOURS.

Exact. Key = sha256(scope + normalized question): case, spacing and trailing punctuation do not
matter.

Semantic (SEMANTIC_CACHE=true). The nearest cached question by embedding (bge-small, pgvector),
accepted only if (1) cosine similarity >= SEMANTIC_CACHE_THRESHOLD and (2) both questions name
exactly the same models, stock numbers, numbers and negation words. Embeddings put "RAV4
towing capacity" and "CR-V towing capacity" close together, and "reliable" / "unreliable" even
closer (0.97); the entity and polarity check is what stops those wrong hits. Calibrate the
threshold on the golden set with evals/cache_threshold.py.

What is not cached: follow-ups in an existing conversation (the answer depends on the thread),
answers written with the user's long-term memories in context (personalised: the agentic path
when memories were recalled), errors, and blocked requests. Everything stored is therefore
generic for its role, and any caller in that role may be served it.
"""
import hashlib
import json
import re
from dataclasses import dataclass

from automind.aliases import models_in, stocks_in
from automind.config import get_settings
from automind.db import connection

# Standalone numbers only: the 4 in "RAV4", the 5 in "CX-5" are part of a model name. "30k" = 30000
NUM_RX = re.compile(r"(?<![A-Za-z-])(\d[\d,]*(?:\.\d+)?)(k)?(?![A-Za-z\d])", re.I)
# Polarity: embeddings score "Is the CR-V reliable?" vs "...unreliable?" at 0.97 and "cover" vs
# "exclude" at 0.94, so negations and un-/non- words must match exactly too.
NEG_RX = re.compile(r"\b(?:not|no|never|without|except|exclud\w*|\w+n't|cannot|"
                    r"un(?!der|til|its?\b|ique|iversal|less)[a-z]{3,}|non-?[a-z]{3,})\b", re.I)


def normalize(question: str) -> str:
    return re.sub(r"\s+", " ", question.lower()).strip().rstrip("?.! ")


def entities(question: str) -> list[str]:
    """What must match for two questions to share an answer: models, stock numbers, numbers and
    negation / polarity words."""
    stocks = stocks_in(question)
    text = question
    for s in stocks:                       # "AC-1042" is a stock number, not the number 1042
        text = re.sub(re.escape(s), " ", text, flags=re.I)
    nums = {str(int(float(n.replace(",", "")) * 1000)) if k else n.replace(",", "")
            for n, k in NUM_RX.findall(text)}
    return sorted({*(f"m:{m}" for m in models_in(question)), *(f"s:{s}" for s in stocks),
                   *(f"n:{n}" for n in nums),
                   *(f"neg:{w.lower()}" for w in NEG_RX.findall(question))})


def scope(endpoint: str, role: str, app_version: str | None) -> str:
    return f"{app_version or 'dev'}|{endpoint}|{role}"


def key(scope_: str, question: str) -> str:
    return hashlib.sha256(f"{scope_}\n{normalize(question)}".encode()).hexdigest()


@dataclass
class Hit:
    response: dict
    kind: str              # "exact" | "semantic"
    similarity: float
    cached_question: str


def lookup(scope_: str, question: str) -> Hit | None:
    s = get_settings()
    if not s.answer_cache:
        return None
    ttl = f"{int(s.answer_cache_ttl_hours)} hours"
    with connection() as conn:
        row = conn.execute(
            "UPDATE answer_cache SET hits = hits + 1 WHERE cache_key = %s "
            "AND created_at > now() - %s::interval RETURNING response, question",
            (key(scope_, question), ttl)).fetchone()
        if row:
            conn.commit()
            return Hit(row[0], "exact", 1.0, row[1])
        if not s.semantic_cache:
            return None
        from automind.retrieval.embed import embed_texts

        vec = embed_texts([normalize(question)])[0]
        row = conn.execute(
            "SELECT id, response, question, 1 - (embedding <=> %s) AS sim FROM answer_cache "
            "WHERE scope = %s AND entities = %s AND created_at > now() - %s::interval "
            "ORDER BY embedding <=> %s LIMIT 1",
            (vec, scope_, entities(question), ttl, vec)).fetchone()
        if row and row[3] >= s.semantic_cache_threshold:
            conn.execute("UPDATE answer_cache SET hits = hits + 1 WHERE id = %s", (row[0],))
            conn.commit()
            return Hit(row[1], "semantic", float(row[3]), row[2])
    return None


def store(scope_: str, question: str, response: dict) -> None:
    if not get_settings().answer_cache:
        return
    from automind.retrieval.embed import embed_texts

    vec = embed_texts([normalize(question)])[0]
    with connection() as conn:
        conn.execute(
            "INSERT INTO answer_cache (cache_key, scope, question, entities, embedding, response) "
            "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (cache_key) DO UPDATE SET "
            "response = EXCLUDED.response, created_at = now(), hits = 0",
            (key(scope_, question), scope_, question, entities(question), vec,
             json.dumps(response, default=str)))
        conn.commit()


def clear() -> int:
    with connection() as conn:
        n = conn.execute("DELETE FROM answer_cache").rowcount
        conn.commit()
    return n

