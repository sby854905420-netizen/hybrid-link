"""Per-process PostgreSQL 16 cluster on a private compute-node socket."""
from contextlib import contextmanager
from pathlib import Path
import os
import fcntl
import shutil
import subprocess
import tarfile
import tempfile
from zipfile import ZipFile

from config import DATA_ROOT as DATA, MODEL_CACHE_ROOT

BASE = MODEL_CACHE_ROOT / "postgres-data"
BIN = Path(os.environ.get("HYBRIDLINK_PG_BIN", MODEL_CACHE_ROOT / "postgres16/usr/lib/postgresql/16/bin"))
PORT = 54641
LIVE = "LiveSQLBench"


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty database resource: {path}")
    return path


def socket_root():
    root = tempfile.gettempdir()
    return root if len(os.fsencode(root)) <= 64 and all(c.isalnum() or c in "/._-" for c in root) else "/tmp"


def pg_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}
    paths = [str(BIN.parent / "lib"), *env.get("LD_LIBRARY_PATH", "").split(os.pathsep)]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, paths))
    return env


def pg(cmd, *args, **kwargs):
    return subprocess.run([str(BIN / cmd), *map(str, args)], env=pg_env(), check=True, **kwargs)


@contextmanager
def started(work, setup=False):
    data = work / "data"
    if len(str(work)) > 81 or not all(c.isalnum() or c in "/._-" for c in str(work)):
        raise ValueError("Use a short, simple local TMPDIR")
    options = (f"-k {work} -p {PORT} -c listen_addresses= -c unix_socket_permissions=0700 "
               "-c max_connections=10 -c shared_buffers=64MB -c jit=off -c timezone=UTC "
               "-c max_parallel_workers_per_gather=0 -c log_min_error_statement=panic")
    if not setup:
        options += " -c default_transaction_read_only=on"
    pg("pg_ctl", "-D", data, "-l", work / "postgres.log", "-o", options, "-w", "start",
       stdout=subprocess.DEVNULL)
    try:
        yield
    finally:
        pg("pg_ctl", "-D", data, "-m", "fast", "-w", "stop", stdout=subprocess.DEVNULL)


def connect(work, db, user):
    import psycopg
    conn = psycopg.connect(host=str(work), hostaddr="", port=PORT, dbname=db, user=user,
                           connect_timeout=5, autocommit=True)
    if conn.info.server_version != 160016 or conn.execute("SHOW listen_addresses").fetchone()[0]:
        conn.close()
        raise RuntimeError("Wrong PostgreSQL version or network listener enabled")
    return conn


def check_postgres():
    if os.geteuid() == 0:
        raise RuntimeError("Run PostgreSQL as an unprivileged user with write access to tool/cache")
    for executable in ("initdb", "pg_ctl", "postgres"):
        require_file(BIN / executable)
        reported = pg(executable, '--version', capture_output=True, text=True).stdout.split()
        if reported[2:3] != ['16.16']:
            raise RuntimeError(f'Expected PostgreSQL 16.16 in {BIN}')
    from .live_archive import ARCHIVE
    require_file(DATA / LIVE / "databases" / ARCHIVE)


def install_postgres(databases):
    check_postgres()
    BASE.mkdir(parents=True, exist_ok=True)
    with (BASE / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _prepare(databases)


def _prepare(databases):
    names = {d["db_id"] for d in databases}
    from . import live_archive
    target = BASE / "pg-template.tar"
    path = DATA / LIVE / "databases" / live_archive.ARCHIVE
    by_name = {db["db_id"]: db for db in databases}
    with require_file(path).open("rb") as stream:
        live_archive.verify(stream)
        if target.exists():
            require_file(target)
            return
        with ZipFile(stream) as z:
            _install(z, names, by_name, target)


def _install(z, names, by_name, target):
    from psycopg import sql
    from . import live_archive
    total = 0
    with tempfile.TemporaryDirectory(prefix="mdbpg-", dir=socket_root()) as tmp:
        work = Path(tmp)
        data = work / "data"
        pg("initdb", "-D", data, "-U", "mdb_owner", "--locale=C", "-E", "UTF8",
           "--auth-local=trust", "--auth-host=reject", stdout=subprocess.DEVNULL)
        with started(work, setup=True), connect(work, "postgres", "mdb_owner") as admin:
            admin.execute("CREATE ROLE mdb_probe LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT")
            admin.execute("ALTER ROLE mdb_probe SET default_transaction_read_only = on")
            admin.execute("ALTER ROLE mdb_probe SET statement_timeout = '5s'")
            admin.execute("ALTER ROLE mdb_probe SET idle_in_transaction_session_timeout = '10s'")
            admin.execute("ALTER ROLE mdb_probe SET temp_file_limit = '64MB'")
            admin.execute("REVOKE ALL ON DATABASE postgres, template1 FROM PUBLIC")
            admin.execute("CREATE ROLE mdb_import NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT")
            for name in sorted(names):
                ident = sql.Identifier(name)
                admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(ident))
                admin.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(ident))
                admin.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO mdb_probe").format(ident))
                with connect(work, name, "mdb_owner") as conn:
                    total += live_archive.restore(conn, z, by_name[name])
                with connect(work, name, "mdb_owner") as conn:
                    conn.execute("REVOKE ALL ON SCHEMA public FROM PUBLIC")
                    conn.execute("GRANT USAGE ON SCHEMA public TO mdb_probe")
                    conn.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO mdb_probe")
                    conn.execute("ANALYZE")
                print("restored", name, flush=True)
            if total != 1996845:
                raise ValueError(f"Unexpected restored row count: {total}")
            admin.execute("ALTER ROLE mdb_owner NOLOGIN")
        (data / "pg_hba.conf").write_text("local all mdb_probe trust\nlocal all all reject\n")
        with tempfile.TemporaryDirectory(dir=BASE) as stage:
            p = Path(stage) / "pg-template.tar"
            with tarfile.open(p, "w") as t:
                t.add(data, arcname="data")
            p.rename(target)


@contextmanager
def cluster():
    """Each invocation gets its own stopped-template copy and socket, even on a shared node."""
    template = require_file(BASE / "pg-template.tar")
    with tempfile.TemporaryDirectory(prefix="mdbpg-", dir=socket_root()) as tmp:
        work = Path(tmp)
        if shutil.disk_usage(work).free < template.stat().st_size:
            raise RuntimeError("Not enough temporary storage to unpack the PostgreSQL template")
        with tarfile.open(template, "r|") as tar:
            for f in tar:
                parts = Path(f.name).parts
                if not parts or parts[0] != "data" or ".." in parts or not (f.isfile() or f.isdir()):
                    raise ValueError("Invalid template member")
                dest = work / f.name
                if f.isdir():
                    dest.mkdir(mode=0o700)
                else:
                    with dest.open("xb") as out:
                        shutil.copyfileobj(tar.extractfile(f), out, 1024*1024)
                    dest.chmod(0o600)
        with started(work):
            yield work
