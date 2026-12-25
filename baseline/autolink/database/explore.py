"""Read-only exploration on explicitly provisioned snapshots. No default target DB."""
import json
import sqlglot
from .routing import bind
import sqlite3
from contextlib import closing, contextmanager
from time import monotonic

def format_result(columns, rows):
    """Keep complete JSON and omit oversized rows instead of cutting through a value."""
    result = dict(columns=columns, rows=[])
    for row in rows:
        result["rows"].append(row)
        if len(json.dumps(result, default=str, ensure_ascii=False)) > 4070:
            result["rows"].pop()
            result["truncated"] = True
            if not result["rows"]:
                result["hint"] = "Row too large. Select fewer columns or shorter values."
            break
    text = json.dumps(result, default=str, ensure_ascii=False)
    if len(text) > 4096:
        return "SQL error: Too many columns. Select fewer columns."
    return text


class SQLiteExplorer:
    def __init__(self, root, databases):
        self.names = {d["db_id"]: set(d["table_names"]) for d in databases}
        self.paths = {d["db_id"]: root / (d["db_id"] + ".sqlite") for d in databases}
        for p in self.paths.values():
            if not p.is_file():
                raise FileNotFoundError(p)

    def __call__(self, sql):
        try:
            db, sql = bind(sql, self.names, "sqlite")
        except (ValueError, sqlglot.errors.SqlglotError, RecursionError) as error:
            return f"SQL error: {str(error)[:300]}"
        allowed = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}
        def authorize(op, arg, func, owner, source):
            if op == sqlite3.SQLITE_FUNCTION:
                return sqlite3.SQLITE_DENY if func in {"load_extension", "readfile", "writefile"} else sqlite3.SQLITE_OK
            return sqlite3.SQLITE_OK if op in allowed else sqlite3.SQLITE_DENY

        uri = self.paths[db].resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
            conn.set_authorizer(authorize)
            deadline = monotonic() + 5
            conn.set_progress_handler(lambda: int(monotonic() > deadline), 1000)
            try:
                cur = conn.execute(sql)
                return format_result([f[0] for f in cur.description], cur.fetchmany(5))
            except (sqlite3.Error, ValueError) as error:
                return f"SQL error: {error}"




@contextmanager
def explorer(bundle):
    if bundle.dialect == "postgres":
        from .cluster import install_postgres, cluster
        from .postgres import ReadOnlyPostgres
        install_postgres(bundle.databases)
        with cluster() as work:
            yield ReadOnlyPostgres(work, bundle.databases)
    elif bundle.dialect == "sqlite":
        yield SQLiteExplorer(bundle.base / "databases", bundle.databases)
    else:
        raise ValueError(bundle.dialect)
