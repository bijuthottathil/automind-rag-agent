"""Agent memory.

Short-term: LangGraph checkpointer keyed by thread_id keeps the message history of one
conversation (InMemorySaver locally; swap in langgraph-checkpoint-postgres in production).
A rolling summary keeps long threads inside the context budget.

Long-term: durable facts about a user (markets, product temperature classes, role) are
extracted after each turn, stored in Postgres with an embedding, and recalled by
similarity at the start of the next turn.
"""
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from regrag.agents.llm import chat
from regrag.db import connection
from regrag.prompt_registry import system
from regrag.retrieval.embed import embed_query, embed_texts

MAX_TURNS_VERBATIM = 6


def checkpointer():
    return InMemorySaver()


class Facts(BaseModel):
    facts: list[str]


def recall(user_id: str, question: str, k: int = 5) -> list[str]:
    with connection() as conn:
        rows = conn.execute(
            "SELECT fact FROM user_memory WHERE user_id = %s ORDER BY embedding <=> %s LIMIT %s",
            (user_id, embed_query(question), k)).fetchall()
    return [r[0] for r in rows]


def remember(user_id: str, question: str) -> list[str]:
    extractor = chat("rewrite").with_structured_output(Facts)
    facts = extractor.invoke([("system", system("memory")), ("user", question)]).facts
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
              "Update the summary in under 120 words, keeping regulatory specifics.")
    return chat("rewrite").invoke(prompt).content
