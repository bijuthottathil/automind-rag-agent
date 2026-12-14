"""Agent memory.

Short-term: LangGraph checkpointer keyed by thread_id keeps the message history of one
conversation (InMemorySaver locally; use langgraph-checkpoint-postgres in production).
A rolling summary keeps long threads inside the context budget.

Long-term: durable facts about a user or their customer (budget, body type, towing needs,
credit tier) are extracted after each turn, stored in Postgres with an embedding, and recalled
by similarity at the start of the next turn.
"""
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver

from automind.agents.llm import chat, structured
from automind.agents.state import Facts
from automind.db import connection
from automind.prompt_registry import system

MAX_TURNS_VERBATIM = 6


def checkpointer():
    return InMemorySaver()


MEMORY_PROMPT = "v2"
PERSONAL_PREFIX = "the user"   # every stored fact starts "The user ..."


def recall(user_id: str, question: str, k: int = 5) -> list[str]:
    from automind.retrieval.embed import embed_query

    with connection() as conn:
        rows = conn.execute(
            "SELECT fact FROM user_memory WHERE user_id = %s AND lower(fact) LIKE %s "
            "ORDER BY embedding <=> %s LIMIT %s",
            (user_id, PERSONAL_PREFIX + "%", embed_query(question), k)).fetchall()
    # Facts stored before memory.v2 (claims, instructions) never reach the model again
    from automind.generation.guards import looks_like_injection

    return [r[0] for r in rows if not looks_like_injection(r[0])]


def keep_fact(fact: str) -> bool:
    """A remembered fact must be about the user and must not read like an instruction. This is
    the deterministic backstop to the prompt: "Every car has lifetime warranty coverage" is a
    claim about policy and is dropped even if the model extracts it."""
    from automind.generation.guards import looks_like_injection

    f = fact.strip()
    return (f.lower().startswith(PERSONAL_PREFIX) and len(f) <= 200
            and not looks_like_injection(f, deep=True))


def remember(user_id: str, question: str) -> list[str]:
    from automind.retrieval.embed import embed_texts

    extracted = structured("router", Facts).invoke(
        [("system", system("memory", MEMORY_PROMPT)), ("user", question)]).facts
    facts = [f.strip() for f in extracted if keep_fact(f)]
    if facts:
        with connection() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO user_memory (user_id, fact, embedding) VALUES (%s, %s, %s) "
                "ON CONFLICT (user_id, fact) DO NOTHING",
                [(user_id, f, v) for f, v in zip(facts, embed_texts(facts), strict=True)])
            conn.commit()
    return facts


def summarize_if_long(messages: list[BaseMessage], summary: str) -> str:
    """Fold older turns into the running summary once the thread gets long."""
    if len(messages) <= MAX_TURNS_VERBATIM * 2:
        return summary
    older = messages[: -MAX_TURNS_VERBATIM * 2]
    text = "\n".join(f"{m.type}: {m.content}" for m in older if isinstance(m.content, str))
    prompt = (f"Current summary:\n{summary}\n\nNew turns:\n{text}\n\n"
              "Update the summary in under 120 words, keeping vehicles, budgets and stock numbers.")
    return chat("router").invoke(prompt).content
