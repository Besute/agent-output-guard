"""PostgreSQL regressions; run directly in a disposable, socket-only Compose project.

Use the pgvector PG16 image and Backend image, mount the source and this file,
set the exact synthetic database settings checked below, and run this file with
Python as the trusted Backend OS user. No Backend or Hermes server is started.
"""

import os
import unittest


@unittest.skipUnless(os.environ.get("RUN_SYNTHETIC_DB_BOOTSTRAP_TESTS") == "1", "requires synthetic PostgreSQL")
class TestPostgresBootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.config import get_settings
        from app.db import engine
        from app.init_databases import main
        from app.mcp_tools import sql_query

        settings = get_settings()
        assert engine.url == engine.url.create(
            "postgresql+psycopg", username="compat_admin", database="compat_service",
            query={"host": "/var/run/postgresql"},
        )
        assert (settings.own_db_name, settings.fis_db_name) == ("compat_own", "compat_registry")
        main()
        cls.sql = staticmethod(sql_query.fn)
        cls.bootstrap = staticmethod(main)

        from sqlalchemy import create_engine
        from app.db import fis_engine, own_engine

        cls.admin = create_engine(engine.url.set(database=settings.own_db_name))
        for db in (engine, own_engine, fis_engine, cls.admin):
            cls.addClassCleanup(db.dispose)

    def test_upgrade_preserves_public_tables_and_sequences(self):
        with self.admin.begin() as conn:
            for statement in (
                'DROP TABLE IF EXISTS public."Legacy Notes"',
                'DROP SEQUENCE IF EXISTS public."Legacy Counter"',
                'CREATE TABLE public."Legacy Notes" (id bigint GENERATED ALWAYS AS IDENTITY, note text)',
                'CREATE SEQUENCE public."Legacy Counter" START WITH 10',
                'INSERT INTO public."Legacy Notes" (note) VALUES (\'before upgrade\')',
            ):
                conn.exec_driver_sql(statement)

        self.bootstrap()
        self.bootstrap()  # A restart must not disturb the transferred objects.
        self.assertEqual(self.sql('SELECT id, note FROM public."Legacy Notes"')["rows"],
                         [{"id": 1, "note": "before upgrade"}])
        self.assertEqual(self.sql('INSERT INTO public."Legacy Notes" (note) '
                                  'VALUES (\'after upgrade\') RETURNING id')["rows"], [{"id": 2}])
        self.assertEqual(self.sql('UPDATE public."Legacy Notes" SET note = \'updated\' WHERE id = 1')
                         ["affected_rows"], 1)
        self.assertEqual(self.sql('DELETE FROM public."Legacy Notes" WHERE id = 2')["affected_rows"], 1)
        self.assertTrue(self.sql('ALTER TABLE public."Legacy Notes" ADD COLUMN detail text')["executed"])
        self.assertEqual(self.sql('SELECT nextval(\'public."Legacy Counter"\') AS n')["rows"], [{"n": 10}])
        self.assertTrue(self.sql('ALTER SEQUENCE public."Legacy Counter" RESTART WITH 40')["executed"])
        self.assertTrue(self.sql('DROP SEQUENCE public."Legacy Counter"')["executed"])
        self.assertTrue(self.sql('DROP TABLE public."Legacy Notes"')["executed"])

    def test_upgrade_preserves_legacy_schema_and_views(self):
        with self.admin.begin() as conn:
            for statement in (
                'DROP SCHEMA IF EXISTS "Old Schema" CASCADE',
                'CREATE SCHEMA "Old Schema"',
                'CREATE TABLE "Old Schema".notes (id serial PRIMARY KEY, note text)',
                'INSERT INTO "Old Schema".notes (note) VALUES (\'legacy\')',
                'CREATE VIEW "Old Schema".notes_view AS SELECT note FROM "Old Schema".notes',
                'CREATE MATERIALIZED VIEW "Old Schema".notes_snapshot AS SELECT * FROM "Old Schema".notes',
            ):
                conn.exec_driver_sql(statement)
        self.bootstrap()
        self.bootstrap()
        self.assertEqual(self.sql('SELECT note FROM "Old Schema".notes_view')["rows"], [{"note": "legacy"}])
        self.assertEqual(self.sql('INSERT INTO "Old Schema".notes (note) VALUES (\'second\') RETURNING id')
                         ["rows"], [{"id": 2}])
        self.assertEqual(self.sql('DELETE FROM "Old Schema".notes WHERE id = 2')["affected_rows"], 1)
        self.assertEqual(self.sql('UPDATE "Old Schema".notes SET note = \'new\'')["affected_rows"], 1)
        self.assertTrue(self.sql('REFRESH MATERIALIZED VIEW "Old Schema".notes_snapshot')["executed"])
        self.assertEqual(self.sql('SELECT note FROM "Old Schema".notes_snapshot')["rows"], [{"note": "new"}])
        self.assertTrue(self.sql('DROP VIEW "Old Schema".notes_view')["executed"])
        self.assertTrue(self.sql('ALTER SCHEMA "Old Schema" RENAME TO "Migrated Schema"')["executed"])
        self.assertTrue(self.sql('DROP SCHEMA "Migrated Schema" CASCADE')["executed"])

    def test_sql_role_cannot_connect_to_service_or_registry_databases(self):
        from sqlalchemy import create_engine
        from sqlalchemy.exc import OperationalError
        from app.db import engine, own_engine

        for database in ("compat_service", "compat_registry"):
            admin = create_engine(engine.url.set(database=database))
            self.addCleanup(admin.dispose)
            with admin.begin() as conn:
                conn.exec_driver_sql('CREATE TABLE IF NOT EXISTS public.protected_probe (id integer)')
        self.bootstrap()
        for database in ("compat_service", "compat_registry"):
            admin = create_engine(engine.url.set(database=database))
            self.addCleanup(admin.dispose)
            with admin.connect() as conn:
                self.assertEqual(conn.exec_driver_sql(
                    "SELECT tableowner FROM pg_tables WHERE schemaname = 'public' AND tablename = 'protected_probe'"
                ).scalar_one(), 'compat_admin')
                self.assertFalse(conn.exec_driver_sql(
                    "SELECT has_database_privilege('mai_mcp_sql', current_database(), 'CREATE')"
                ).scalar_one())
            protected = create_engine(own_engine.url.set(database=database))
            try:
                with self.assertRaisesRegex(OperationalError, "permission denied for database"):
                    with protected.connect():
                        pass
            finally:
                protected.dispose()

    def test_upgrade_leaves_extension_and_mixed_schema_protected(self):
        from sqlalchemy.exc import ProgrammingError

        with self.admin.begin() as conn:
            for statement in (
                'CREATE SCHEMA compat_mixed',
                'CREATE FUNCTION compat_mixed.private_func() RETURNS int LANGUAGE sql SECURITY DEFINER AS \'SELECT 1\'',
                'REVOKE EXECUTE ON FUNCTION compat_mixed.private_func() FROM PUBLIC',
                'CREATE SCHEMA compat_extension',
                'CREATE TABLE compat_extension.member (id integer)',
                'ALTER EXTENSION vector ADD TABLE compat_extension.member',
                'CREATE TABLE public.compat_extension_member (id integer)',
                'ALTER EXTENSION vector ADD TABLE public.compat_extension_member',
            ):
                conn.exec_driver_sql(statement)
        try:
            self.bootstrap()
            self.assertEqual(self.sql("SELECT '[1,2]'::vector::text AS v")["rows"], [{"v": "[1,2]"}])
            for statement in (
                'ALTER EXTENSION vector DROP TABLE public.compat_extension_member',
                'ALTER TABLE public.compat_extension_member ADD COLUMN nope int',
                'DROP SCHEMA compat_mixed CASCADE',
                'ALTER SCHEMA compat_extension RENAME TO compat_forbidden_rename',
            ):
                with self.subTest(statement=statement):
                    with self.assertRaises(ProgrammingError) as error:
                        self.sql(statement)
                    self.assertEqual(error.exception.orig.sqlstate, '42501')
            with self.admin.connect() as conn:
                self.assertEqual(conn.exec_driver_sql("SELECT compat_mixed.private_func()").scalar_one(), 1)
        finally:
            with self.admin.begin() as conn:
                conn.exec_driver_sql('ALTER EXTENSION vector DROP TABLE public.compat_extension_member')
                conn.exec_driver_sql('DROP TABLE public.compat_extension_member')
                conn.exec_driver_sql('ALTER EXTENSION vector DROP TABLE compat_extension.member')
                conn.exec_driver_sql('DROP SCHEMA compat_extension CASCADE')
                conn.exec_driver_sql('DROP SCHEMA IF EXISTS compat_mixed CASCADE')

    def test_sql_tool_can_create_and_drop_schema(self):
        self.assertTrue(self.sql('CREATE SCHEMA "New Schema"')["executed"])
        self.assertTrue(self.sql('CREATE TABLE "New Schema".notes (note text)')["executed"])
        self.assertEqual(self.sql('INSERT INTO "New Schema".notes VALUES (\'synthetic\')')["affected_rows"], 1)
        self.assertEqual(self.sql('SELECT note FROM "New Schema".notes')["rows"], [{"note": "synthetic"}])
        self.assertTrue(self.sql('DROP SCHEMA "New Schema" CASCADE')["executed"])


if __name__ == "__main__":
    unittest.main()
