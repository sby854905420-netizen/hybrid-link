"""Per-question database access. No arbitrary schema introspection or raw errors."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
from time import monotonic
from zipfile import ZipFile

from .guard import Rejected, validate
from .functions import SQLITE_BUILTINS


def preview(cursor):
    def cell(value):
        if value is None or isinstance(value, (float, int)):
            return value
        return str(value)[:160]
    rows = cursor.fetchmany(5)
    return json.dumps({"columns": [d[0] for d in cursor.description][:12],
                       "sample": [[cell(v) for v in row[:12]] for row in rows]},
                      ensure_ascii=False).replace("\ufffd", r"\ufffd")[:3000]


@contextmanager
def sqlite_reader(path, tables, ctes=()):
    allowed = {t.casefold(): {c.casefold() for c in cs} for t, cs in tables.items()}

    def authorize(op, table, field, database, source):
        if op == sqlite3.SQLITE_READ:
            # SQLite emits a column-less read for COUNT(*) on a materialized CTE.
            if database is None and field == "" and table.casefold() in ctes:
                return sqlite3.SQLITE_OK
            cols = allowed.get(table.casefold())
            if (database in (None, "main") and cols is not None and
                    (not field or field.casefold() in cols)):
                return sqlite3.SQLITE_OK
        if op == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if op == sqlite3.SQLITE_FUNCTION and (field or "").lower() in SQLITE_BUILTINS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, cached_statements=0)) as conn:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
        conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        conn.set_authorizer(authorize)
        yield conn


def sqlite_query(path, tables, query, *, collect=False, timeout=10):
    ctes = validate(query, tables, "sqlite")
    with sqlite_reader(path, tables, ctes) as conn:
        deadline = monotonic() + timeout
        conn.set_progress_handler(lambda: monotonic() >= deadline, 10000)
        try:
            cursor = conn.execute(query)
            return list(cursor) if collect else preview(cursor)
        except (sqlite3.Error, UnicodeError, OverflowError):
            raise Rejected("SQLite execution failed or timed out. Check the visible fields and SQL.") from None


class Postgres:
    """Private local cluster. Only the owner loads data. Model SQL runs as av_reader."""
    def __init__(self, work, archive, bundle):
        self.work, self.archive, self.bundle = work, archive, bundle
        self.loaded = set()
        self.active = {}

    def load(self, db):
        from baseline.autolink.database.cluster import connect
        from baseline.autolink.database.live_archive import restore
        from psycopg import sql
        if db not in self.loaded:
            with connect(self.work, "postgres", "mdb_owner") as admin:
                admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(db)))
            with connect(self.work, db, "mdb_owner") as admin:
                restore(admin, self.archive, self.bundle.db_by_id[db])
                admin.execute("REVOKE ALL ON SCHEMA public FROM PUBLIC")
                admin.execute("ANALYZE")
            self.loaded.add(db)

    def prepare(self, db, tables):
        from baseline.autolink.database.cluster import connect
        from psycopg import sql
        if self.active.get(db) == tables:
            return
        self.load(db)
        with connect(self.work, db, "mdb_owner") as admin, admin.transaction():
            # The instance and this schema exist only within this run's temporary directory.
            admin.execute("DROP SCHEMA IF EXISTS av_visible CASCADE")
            admin.execute("CREATE SCHEMA av_visible")
            for table, columns in tables.items():
                fields = sql.SQL(", ").join(map(sql.Identifier, columns))
                admin.execute(sql.SQL("CREATE VIEW av_visible.{0} AS SELECT {1} FROM public.{0}")
                              .format(sql.Identifier(table), fields))
            admin.execute("GRANT USAGE ON SCHEMA av_visible TO av_reader")
            admin.execute("GRANT SELECT ON ALL TABLES IN SCHEMA av_visible TO av_reader")
        self.active[db] = tables

    def __call__(self, db, tables, query):
        from baseline.autolink.database.cluster import connect
        import psycopg
        validate(query, tables, "postgres")
        self.prepare(db, tables)
        with connect(self.work, db, "av_reader") as reader:
            try:
                with reader.transaction(force_rollback=True):
                    reader.execute("SET TRANSACTION READ ONLY")
                    reader.execute("SET LOCAL search_path = av_visible, pg_catalog")
                    reader.execute("SET LOCAL statement_timeout = '10s'")
                    statement = "SELECT * FROM (\n" + query.rstrip().removesuffix(";") + "\n) AS answer LIMIT 5"
                    return preview(reader.execute(statement, prepare=True))
            except psycopg.errors.ConfigurationLimitExceeded:
                raise Rejected("Query exceeded temporary storage limit. Reduce join sizes.") from None
            except psycopg.OperationalError as exc:
                if not isinstance(exc, psycopg.errors.QueryCanceled):
                    raise
                raise Rejected("Query timed out.") from None
            except psycopg.Error:
                raise Rejected("PostgreSQL execution failed. Check the visible fields and SQL.") from None


@contextmanager
def database(bundle, static=False):
    if static:
        yield None
    elif bundle.dialect == "sqlite":
        def execute(db, tables, query):
            return sqlite_query(bundle.base / "databases" / (db + ".sqlite"), tables, query)
        yield execute
    elif bundle.dialect == "postgres":
        from baseline.autolink.database import cluster as pg, live_archive
        pg.check_postgres()
        with tempfile.TemporaryDirectory(prefix="avsql-", dir=pg.socket_root()) as temp:
            work = Path(temp)
            pg.pg("initdb", "-D", work / "data", "-U", "mdb_owner", "--locale=C", "-E", "UTF8",
                  "--auth-local=trust", "--auth-host=reject", stdout=subprocess.DEVNULL)
            with pg.started(work, setup=True):
                with pg.connect(work, "postgres", "mdb_owner") as admin:
                    admin.execute("CREATE ROLE mdb_import NOLOGIN")
                    admin.execute("CREATE ROLE av_reader LOGIN NOSUPERUSER NOINHERIT")
                    admin.execute("ALTER ROLE av_reader SET default_transaction_read_only = on")
                    admin.execute("ALTER ROLE av_reader SET temp_file_limit = '64MB'")
                with (bundle.base / "databases" / live_archive.ARCHIVE).open("rb") as stream:
                    live_archive.verify(stream)
                    with ZipFile(stream) as archive:
                        yield Postgres(work, archive, bundle)
    else:
        raise RuntimeError("Snowflake execution is unavailable. Specify --static for generation without DB feedback.")
