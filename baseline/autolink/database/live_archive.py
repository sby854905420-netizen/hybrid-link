"""Import the exact Large v1 per-table export into an empty private PostgreSQL database."""
import hashlib
import re

ARCHIVE = "postgre_table_dumps_large.zip"
SHA256 = "8af9a1459125bda5affe5b5b68211e458724b79a8da02825ec74fd896ff69258"


def verify(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("Unexpected LiveSQLBench Large v1 archive")
    stream.seek(0)


def _insert(conn, data):
    # Only the verified pg_dump layout. Group adjacent tuples without interpreting cell literals.
    start = data.find(b"\nINSERT INTO ")
    if start < 0:
        return 0
    header, sep, _ = data[start + 1:start + 10000].partition(b" VALUES (")
    if not sep or b"\n" in header:
        raise ValueError("Invalid INSERT header")
    mark = b"\n" + header + b" VALUES "
    end = data.find(b");\n\n", data.rfind(mark))
    if end < 0:
        end = data.rfind(b");\n", start)
    count = 0
    batch = []
    while start >= 0:
        following = data.find(mark, start + len(mark))
        stop = following if following >= 0 else end + 1
        row = data[start + len(mark):stop].rstrip().removesuffix(b";")
        if not row.startswith(b"(") or not row.endswith(b")"):
            raise ValueError("Invalid INSERT tuple")
        batch.append(row)
        if len(batch) == 500 or following < 0:
            cur = conn.execute(header + b" VALUES " + b",".join(batch), prepare=True)
            if cur.rowcount != len(batch):
                raise ValueError("Partial INSERT")
            count += cur.rowcount
            batch.clear()
        start = following
    if count != data.count(b"\nINSERT INTO "):
        raise ValueError("Unexpected INSERT count")
    return count


def restore(conn, archive, db):
    """Load only enums, tables, data and primary/unique keys. Never execute installer scripts."""
    prefix = f"postgre_table_dumps_large/{db['db_id']}_template/"
    conn.execute("CREATE EXTENSION citext")
    conn.execute("CREATE EXTENSION hstore")
    conn.execute("GRANT CREATE ON SCHEMA public TO mdb_import")
    rows = 0
    with conn.transaction():
        conn.execute("SET LOCAL ROLE mdb_import")
        enums = prefix + "enum_definitions.sql"
        if enums in archive.namelist():
            for line in archive.read(enums).decode().splitlines():
                if line.strip():
                    if not line.strip().startswith("CREATE TYPE "):
                        raise ValueError("Invalid enum definition")
                    conn.execute(line, prepare=True)
        for table in db["table_names"]:
            data = archive.read(prefix + table + ".sql")
            ddl = re.search(rb"^CREATE TABLE public\..*?^\);", data, re.S | re.M)
            if not ddl:
                raise ValueError("Missing table DDL")
            conn.execute(ddl[0].decode(), prepare=True)
            rows += _insert(conn, data)
            for stmt in re.findall(rb"^ALTER TABLE ONLY public\.[^\n]+\n    ADD CONSTRAINT [^\n]+ (?:PRIMARY KEY|UNIQUE) [^\n]+;", data, re.M):
                conn.execute(stmt, prepare=True)
            del data
    conn.execute("REVOKE CREATE ON SCHEMA public FROM mdb_import")
    return rows
