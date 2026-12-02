"""Connection and transaction primitives for the PostgreSQL repositories."""

from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy.engine import make_url

from app.config.settings import settings


def enabled() -> bool:
    return settings.database_url.startswith(("postgresql:", "postgresql+"))


def database_source() -> str:
    return "postgresql" if enabled() else "sqlite"


class Row(tuple):
    """Keep the repositories' positional and named column access."""

    def __new__(cls, values, names):
        row = super().__new__(cls, values)
        row.names = names
        return row

    def __getitem__(self, key):
        return super().__getitem__(self.names[key] if isinstance(key, str) else key)


def _rows(cursor):
    names = {column.name: index for index, column in enumerate(cursor.description or ())}
    return lambda values: Row(values, names)


@lru_cache(maxsize=1)
def pool():
    from psycopg_pool import ConnectionPool

    dsn = make_url(settings.database_url).set(drivername="postgresql")
    return ConnectionPool(
        dsn.render_as_string(hide_password=False),
        kwargs={"row_factory": _rows, "connect_timeout": 5},
        min_size=0,
        max_size=8,
        timeout=10,
        open=True,
    )


class Connection:
    def __init__(self, raw):
        self.raw = raw

    def execute(self, sql, params=()):
        return self.raw.execute(sql.replace("?", "%s"), params)


@contextmanager
def connect():
    with pool().connection() as raw:
        raw.execute(
            "SET LOCAL search_path TO pg_catalog, catalog, commerce, identity, memory, runtime"
        )
        yield Connection(raw)


def lock(conn, key: str, *, shared: bool = False):
    if isinstance(conn, Connection):
        function = "pg_advisory_xact_lock_shared" if shared else "pg_advisory_xact_lock"
        conn.execute(f"SELECT {function}(hashtextextended(?, 0))", (key,))


def begin_write(conn, key: str):
    if isinstance(conn, Connection):
        lock(conn, key)
    else:
        conn.execute("BEGIN IMMEDIATE")


def duplicate(error: Exception) -> bool:
    return getattr(error, "sqlstate", None) == "23505"
