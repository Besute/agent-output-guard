"""Idempotent bootstrap for the three-database architecture.

Runs before ``alembic upgrade head`` (see the backend entrypoint) and makes
sure the Postgres server holds the three independent databases:

- the Backend service database (name from ``DATABASE_URL``) — created by
  Postgres itself (``POSTGRES_DB``); alembic manages its schema;
- the agent's own database (``own_db_name``, default ``mai_agent``) —
  applicants, applications, ege_scores, ratings, knowledge_*;
- the synthetic ФИС ГИА database (``fis_db_name``, default ``mai_fis_gia``) —
  the EGE results source, seeded from ``fixtures/synthetic_ege_registry.json``.

SQLite (unit tests) is a single file: no separate databases are needed and
only the table layouts are ensured.
"""

import json
from pathlib import Path

from pydantic import TypeAdapter
from sqlalchemy import create_engine, text

from app.config import get_settings
from app.db import Base, MCP_SQL_ROLE, _url_for_db_name, engine, fis_engine, own_engine
from app.synthetic_ege_registry import SyntheticCandidateInput, SyntheticEgeInput, load_fixture

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "fixtures" / "synthetic_ege_registry.json"

OWN_BUSINESS_DDL = """
CREATE TABLE IF NOT EXISTS applicants (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    full_name TEXT NOT NULL,
    date_of_birth DATE,
    contact TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ege_scores (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    applicant_id UUID NOT NULL REFERENCES applicants(id) ON DELETE CASCADE,
    candidate_id TEXT,
    subject TEXT NOT NULL,
    year INTEGER NOT NULL,
    score INTEGER NOT NULL CHECK (score BETWEEN 0 AND 100),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (applicant_id, subject, year)
);

CREATE TABLE IF NOT EXISTS applications (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    applicant_id UUID NOT NULL REFERENCES applicants(id) ON DELETE CASCADE,
    program_code TEXT NOT NULL,
    program_name TEXT,
    form TEXT NOT NULL CHECK (form IN ('budget', 'paid')),
    status TEXT NOT NULL DEFAULT 'new',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ratings (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    program_code TEXT NOT NULL,
    form TEXT NOT NULL,
    year INTEGER NOT NULL,
    applicant_id UUID NOT NULL REFERENCES applicants(id) ON DELETE CASCADE,
    place INTEGER,
    total_score NUMERIC(6, 2),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (program_code, form, year, applicant_id)
);
"""


def _ensure_server_databases() -> None:
    """Create the agent and registry databases on the isolated PostgreSQL server."""
    settings = get_settings()
    url = engine.url
    names = {url.database, settings.own_db_name, settings.fis_db_name}
    if url.get_backend_name() != "postgresql" or len(names) != 3 or not all(names):
        raise RuntimeError("The service, agent and registry require three distinct PostgreSQL databases")
    if not url.username or url.username == MCP_SQL_ROLE:
        raise RuntimeError("PostgreSQL requires a service identity separate from the MCP role")
    # CREATE DATABASE must run outside a transaction block.
    server = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with server.connect() as conn:
            if not conn.scalar(text(
                "SELECT inet_client_addr() IS NULL AND current_setting('listen_addresses') = ''"
            )):
                raise RuntimeError("PostgreSQL must use a private local socket with TCP disabled")
            quote = server.dialect.identifier_preparer.quote_identifier
            for name in (settings.own_db_name, settings.fis_db_name):
                exists = conn.scalar(text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name})
                if not exists:
                    conn.exec_driver_sql(f"CREATE DATABASE {quote(name)}")
    finally:
        server.dispose()


def _ensure_sql_role() -> None:
    """Give the SQL tool DDL/DML in its own database, not access to the others."""
    settings = get_settings()
    quote = engine.dialect.identifier_preparer.quote_identifier
    role = quote(MCP_SQL_ROLE)
    with engine.begin() as conn:
        conn.exec_driver_sql("SET LOCAL search_path TO pg_catalog")
        safe = conn.scalar(text(
            "SELECT rolcanlogin AND NOT (rolsuper OR rolcreaterole OR rolcreatedb "
            "OR rolreplication OR rolbypassrls) AND NOT EXISTS "
            "(SELECT 1 FROM pg_auth_members WHERE member = pg_roles.oid) "
            "FROM pg_roles WHERE rolname = :role"
        ), {"role": MCP_SQL_ROLE})
        if safe is None:
            conn.exec_driver_sql(
                f"CREATE ROLE {role} LOGIN NOSUPERUSER NOCREATEROLE NOCREATEDB "
                "NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD NULL"
            )
        elif not safe:
            raise RuntimeError("The existing MCP SQL role has incompatible privileges")
        service_db = engine.url.database
        assert service_db is not None
        for name in (service_db, settings.fis_db_name):
            conn.exec_driver_sql(f"REVOKE CONNECT ON DATABASE {quote(name)} FROM PUBLIC, {role}")
            if conn.scalar(text("SELECT has_database_privilege(:role, :name, 'CONNECT')"),
                           {"role": MCP_SQL_ROLE, "name": name}):
                raise RuntimeError("The MCP SQL role can still connect to a protected database")
        conn.exec_driver_sql(f"GRANT CONNECT, CREATE ON DATABASE {quote(settings.own_db_name)} TO {role}")


# A schema owner can DROP SCHEMA CASCADE even if objects inside have other
# owners. Only transfer ordinary legacy schemas after checking their contents.
# PostgreSQL changes ownership of a table's indexes, row type, TOAST and
# owned sequences with the table. Do not separately ALTER those sequences.
_LEGACY_OBJECTS = text("""
    WITH eligible_schemas AS (
        SELECT n.oid, n.nspname FROM pg_namespace n
        WHERE n.nspname = 'public' OR (
            n.nspowner = current_user::regrole
            AND left(n.nspname, 3) <> 'pg_' AND n.nspname <> 'information_schema'
            AND NOT EXISTS (SELECT FROM pg_extension e WHERE e.extnamespace = n.oid)
            AND NOT EXISTS (
                SELECT FROM pg_depend d WHERE d.classid = 'pg_namespace'::regclass
                  AND d.objid = n.oid AND d.deptype IN ('e', 'x')
            )
        )
    ), extension_members AS (
        SELECT classid, objid FROM pg_depend WHERE deptype IN ('e', 'x')
    ), owned_sequences AS (
        SELECT d.objid AS seq, d.refobjid AS parent FROM pg_depend d
        JOIN pg_class c ON c.oid = d.objid AND c.relkind = 'S'
        WHERE d.classid = 'pg_class'::regclass AND d.refclassid = 'pg_class'::regclass
          AND d.deptype IN ('a', 'i')
    ), safe_relations AS (
        SELECT c.oid, c.relnamespace, c.relname, c.relkind
        FROM pg_class c JOIN eligible_schemas n ON n.oid = c.relnamespace
        WHERE c.relowner = current_user::regrole AND c.relkind IN ('r', 'v', 'm', 'S')
          AND NOT c.relispartition AND NOT c.relrowsecurity
          AND NOT EXISTS (SELECT FROM pg_policy p WHERE p.polrelid = c.oid)
          AND NOT EXISTS (SELECT FROM pg_inherits i WHERE c.oid IN (i.inhrelid, i.inhparent))
          AND NOT EXISTS (SELECT FROM pg_trigger t WHERE t.tgrelid = c.oid AND NOT t.tgisinternal)
          AND NOT EXISTS (SELECT FROM pg_rewrite r WHERE r.ev_class = c.oid AND r.rulename <> '_RETURN')
          AND NOT EXISTS (
              SELECT FROM extension_members e WHERE e.classid = 'pg_class'::regclass
                AND (e.objid = c.oid OR e.objid IN (SELECT seq FROM owned_sequences WHERE parent = c.oid)
                     OR e.objid IN (SELECT indexrelid FROM pg_index WHERE indrelid = c.oid))
          )
    ), safe_schemas AS (
        SELECT n.oid, n.nspname FROM eligible_schemas n
        WHERE n.nspname <> 'public' AND NOT EXISTS (
            SELECT FROM pg_depend d
            WHERE d.refclassid = 'pg_namespace'::regclass AND d.refobjid = n.oid
              AND NOT (d.classid = 'pg_class'::regclass
                       AND d.objid IN (SELECT oid FROM safe_relations))
        )
    )
    SELECT nspname, nspname AS name, 'schema' AS kind FROM safe_schemas
    UNION ALL
    SELECT n.nspname, c.relname, c.relkind::text
    FROM safe_relations c JOIN eligible_schemas n ON n.oid = c.relnamespace
    WHERE (n.nspname = 'public' OR n.oid IN (SELECT oid FROM safe_schemas))
      AND c.oid NOT IN (SELECT seq FROM owned_sequences)
""")


def _prepare_agent_schema() -> None:
    """Preserve safe legacy relations in the agent database only.

    Before deploying, back up the agent database and inspect custom objects
    and their dependencies (including dependencies of protected objects on
    agent data, since ownership allows DROP CASCADE). Bootstrap transfers only
    plain tables, views, materialized views, sequences and plain schemas owned
    by the legacy service identity. It skips extension objects, mixed schemas,
    RLS, partitions/inheritance, user triggers/rules, routines and custom types.
    For skipped objects: pause agent access, connect as the administrator to
    the configured agent database only, and review each object and dependency.
    Use schema-qualified ALTER ... OWNER TO mai_mcp_sql only for confirmed agent
    objects. Recreate reviewed safe routines as SECURITY INVOKER under the
    new role; keep extensions and privileged code admin-owned and separate from
    agent-owned objects. Verify read/write/DDL under the SQL role before resuming.
    """
    settings = get_settings()
    admin = create_engine(_url_for_db_name(settings.database_url, settings.own_db_name))
    quote = admin.dialect.identifier_preparer.quote_identifier
    role = quote(MCP_SQL_ROLE)
    kinds = {"r": "TABLE", "v": "VIEW", "m": "MATERIALIZED VIEW", "S": "SEQUENCE", "schema": "SCHEMA"}
    try:
        with admin.begin() as conn:
            conn.exec_driver_sql("SET LOCAL search_path TO pg_catalog")
            conn.exec_driver_sql("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
            if not conn.scalar(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")):
                if conn.scalar(text("SELECT has_schema_privilege(:role, 'public', 'CREATE')"),
                               {"role": MCP_SQL_ROLE}):
                    raise RuntimeError("Install the missing vector extension in a trusted schema first")
                conn.exec_driver_sql("CREATE EXTENSION vector WITH SCHEMA public")
            conn.exec_driver_sql(f"GRANT USAGE, CREATE ON SCHEMA public TO {role}")
            objects = conn.execute(_LEGACY_OBJECTS).all()
            for schema, name, kind in sorted(objects, key=lambda row: row.kind != "schema"):
                target = quote(name) if kind == "schema" else f"{quote(schema)}.{quote(name)}"
                conn.exec_driver_sql(f"ALTER {kinds[kind]} {target} OWNER TO {role}")
    finally:
        admin.dispose()


def _seed_fis() -> None:
    """Ensure ФИС tables exist and hold the synthetic fixture (idempotent)."""
    tables = {
        "synthetic_ege_candidates": Base.metadata.tables["synthetic_ege_candidates"],
        "synthetic_ege_results": Base.metadata.tables["synthetic_ege_results"],
    }
    with fis_engine.begin() as conn:
        for table in tables.values():
            table.create(bind=conn, checkfirst=True)

    raw = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    candidates = TypeAdapter(list[SyntheticCandidateInput]).validate_python(raw.get("candidates", []))
    results = TypeAdapter(list[SyntheticEgeInput]).validate_python(raw.get("results", []))
    if not candidates and not results:
        return
    with fis_engine.connect() as conn:
        existing = conn.execute(text("SELECT count(*) FROM synthetic_ege_candidates")).scalar()
    if existing:
        return  # registry already loaded; the fixture is the only supported writer
    from app.db import FisSessionLocal

    with FisSessionLocal() as db:
        load_fixture(db, candidates, results)
    print(f"[init-databases] seeded ФИС ГИА: {len(candidates)} candidates, {len(results)} results")


def _ensure_own() -> None:
    """Create agent tables with the agent role, not the bootstrap identity."""
    with own_engine.begin() as conn:
        for name in ("knowledge_sources", "knowledge_chunks"):
            Base.metadata.tables[name].create(bind=conn, checkfirst=True)
        for statement in filter(None, (part.strip() for part in OWN_BUSINESS_DDL.split(";"))):
            conn.execute(text(statement))


def main() -> None:
    if engine.dialect.name == "sqlite":
        with engine.begin() as conn:
            for table in (
                Base.metadata.tables["knowledge_sources"],
                Base.metadata.tables["knowledge_chunks"],
                Base.metadata.tables["synthetic_ege_candidates"],
                Base.metadata.tables["synthetic_ege_results"],
            ):
                table.create(bind=conn, checkfirst=True)
        _seed_fis_sqlite()
        print("[init-databases] sqlite: single-file layout ensured")
        return
    _ensure_server_databases()
    _ensure_sql_role()
    _prepare_agent_schema()
    _ensure_own()
    _seed_fis()
    print("[init-databases] three-database layout ready")


def _seed_fis_sqlite() -> None:
    """Seed the ФИС fixture into the shared SQLite file (unit-test layout)."""
    raw = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    candidates = TypeAdapter(list[SyntheticCandidateInput]).validate_python(raw.get("candidates", []))
    results = TypeAdapter(list[SyntheticEgeInput]).validate_python(raw.get("results", []))
    if not candidates and not results:
        return
    from app.db import FisSessionLocal

    with FisSessionLocal() as db:
        from sqlalchemy import text

        existing = db.execute(text("SELECT count(*) FROM synthetic_ege_candidates")).scalar()
        if not existing:
            load_fixture(db, candidates, results)


if __name__ == "__main__":
    main()
