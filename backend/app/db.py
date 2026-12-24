"""Database engines for the three-database architecture.

- ``engine`` / ``SessionLocal`` — the Backend's service database
  (sessions, published chat messages, Telegram checkpoints and migrations).
- ``own_engine`` / ``OwnSessionLocal`` — the agent's own database
  (applicants, applications, ege_scores, ratings, knowledge_*); this is the
  database the ``sql_query`` MCP tool exposes to the agent.
- ``fis_engine`` / ``FisSessionLocal`` — the synthetic ФИС ГИА database
  (EGE results source); exposed to the agent read-only through the ФИС MCP
  tools.

PostgreSQL connections use the service's local socket. The open SQL tool
uses a separate unprivileged role; only trusted Backend code uses the
service role. For SQLite (unit tests) all three point at the same file.
"""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


settings = get_settings()
database_url = settings.database_url
MCP_SQL_ROLE = "mai_mcp_sql"
engine_options = {"pool_pre_ping": True}
if database_url.startswith("sqlite"):
    engine_options["connect_args"] = {"check_same_thread": False}


def _url_for_db_name(url: str, db_name: str) -> URL:
    """Return ``url`` with the database name swapped in (no-op for SQLite)."""
    parsed = make_url(url)
    return parsed if parsed.get_backend_name() == "sqlite" else parsed.set(database=db_name)


def _make_engine(url: str | URL):
    options = dict(engine_options)
    return create_engine(url, **options)


# Service database (Backend operational data).
engine = _make_engine(database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

# The agent's own database (sql_query MCP target).
_own_url = _url_for_db_name(database_url, settings.own_db_name)
if _own_url.get_backend_name() == "postgresql":
    _own_url = URL.create(
        _own_url.drivername, username=MCP_SQL_ROLE, host=_own_url.host, port=_own_url.port,
        database=_own_url.database, query=_own_url.query,
    )
own_engine = _make_engine(_own_url)
OwnSessionLocal = sessionmaker(bind=own_engine, autoflush=False, autocommit=False)

# Synthetic ФИС ГИА database (ФИС MCP tools target).
fis_engine = _make_engine(_url_for_db_name(database_url, settings.fis_db_name))
FisSessionLocal = sessionmaker(bind=fis_engine, autoflush=False, autocommit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
