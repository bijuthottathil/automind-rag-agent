from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from psycopg_pool import ConnectionPool

from automind.config import get_settings


def _configure(conn: psycopg.Connection) -> None:
    from pgvector.psycopg import register_vector
    register_vector(conn)


@lru_cache
def pool() -> ConnectionPool:
    s = get_settings()
    return ConnectionPool(s.database_url, configure=_configure, open=True, min_size=1,
                          max_size=10, kwargs={"options": f"-c search_path={s.db_schema},public"})


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with pool().connection() as conn:
        yield conn


@contextmanager
def readonly() -> Iterator[psycopg.Connection]:
    """Connection for SQL tools: read-only transaction, short statement timeout, reader role."""
    with pool().connection() as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '3s'")
            conn.execute("SET LOCAL ROLE automind_reader")
            yield conn
