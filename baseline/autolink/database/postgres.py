"""The AutoLink PostgreSQL probe only accepts catalog-bound, single-owner SELECTs."""
from contextlib import closing
from .cluster import connect
from .explore import format_result

from .routing import bind

class ReadOnlyPostgres:
    def __init__(self, work, databases):
        self.work = work
        self.names = {d["db_id"]: set(d["table_names"]) for d in databases}

    def __call__(self, sql):
        import psycopg
        import sqlglot
        try:
            db, query = bind(sql, self.names, "postgres")
        except (ValueError, sqlglot.errors.SqlglotError, RecursionError) as error:
            return f"SQL error: {str(error)[:300]}"
        # Connection faults must reach the runner as infrastructure errors.
        with closing(connect(self.work, db, "mdb_probe")) as conn:
            try:
                with conn.transaction(force_rollback=True):
                    conn.execute("SET TRANSACTION READ ONLY")
                    conn.execute("SET LOCAL search_path = pg_catalog, public")
                    conn.execute("SET LOCAL statement_timeout = '5s'")
                    conn.execute("SET LOCAL lock_timeout = '1s'")
                    # Extended protocol disallows multiple statements. Fetch at most five rows.
                    cur = conn.execute(f"SELECT * FROM ({query}) AS mdb_view LIMIT 5", prepare=True)
                    return format_result([f.name for f in cur.description], cur.fetchall())
            except (psycopg.ProgrammingError, psycopg.DataError, psycopg.errors.QueryCanceled,
                    psycopg.errors.LockNotAvailable, psycopg.errors.ConfigurationLimitExceeded,
                    psycopg.errors.DiskFull) as error:
                return "SQL error: " + (error.diag.message_primary or error.sqlstate or str(error))[:300]
