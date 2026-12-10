from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from regrag.config import get_settings


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


@lru_cache
def pool() -> ConnectionPool:
    return ConnectionPool(get_settings().database_url, configure=_configure, open=True)


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    with pool().connection() as conn:
        yield conn
