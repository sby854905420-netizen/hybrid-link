"""Offline-only access to the privately supplied LiveSQLBench Large v1 answers."""
from hashlib import sha256
import json
from pathlib import Path
from functools import lru_cache

import psycopg

from avsql.guard import validate, Rejected
from execution import matches
from baseline.autolink.database.cluster import connect
from tool.json_utils import load_json

GOLD_NAME = "livesqlbench_large_v1_gt_kg_testcases_20260302.jsonl"
GOLD_SHA256 = "be6433ea0687c37e2b6a901acbe000667d073da8dec2f08e79686995d2f8d5b1"


def references(bundle):
    base = bundle.base
    path = base / "private" / GOLD_NAME
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != GOLD_SHA256:
        raise ValueError("Unexpected LiveSQLBench reference snapshot")
    ids = load_json(base / "paper/id_map.json")
    questions = {q["id"]: q["question"] for q in bundle.questions}
    owners = {t["id"]: t["db_id"] for t in load_json(base / "paper/targets.json")}
    source = {r["instance_id"]: r for r in map(json.loads, (base / "raw/raw.jsonl").read_text().splitlines())}
    out = {}
    for row in map(json.loads, raw.splitlines()):
        key = row["instance_id"]
        qid = ids.get(key)
        if qid not in questions:
            continue
        orig = source[key]
        if (qid in out or orig["query"] != questions[qid] or orig["selected_database"] != owners[qid]
                or orig["category"].lower() != "query" or orig["preprocess_sql"] or orig["clean_up_sqls"]
                or row["test_cases"] or len(row["sol_sql"]) != 1):
            raise ValueError(f"Unexpected benchmark row: {key}")
        if not isinstance(orig["conditions"]["order"], bool):
            raise ValueError(f"Invalid order flag for {key}")
        out[qid] = (owners[qid], row["sol_sql"][0], orig["conditions"])
    if out.keys() != questions.keys():
        raise ValueError("Incomplete LiveSQLBench reference mapping")
    return out


def freeze(v):
    if isinstance(v, (list, dict)):
        return json.dumps(v, sort_keys=True, ensure_ascii=False)
    return v


def pg_rows(pg, owner, tables, query, timeout):
    """Fully consume the SQL on a private instance. Never expose evaluation to generation."""
    if tables is not None:
        validate(query, tables, "postgres")
        pg.prepare(owner, tables)
        role, search_path = "av_reader", "av_visible, pg_catalog"
    else:
        # Only the checksummed, fixed query subset uses this separate read-only role.
        if owner not in pg.loaded:
            pg.load(owner)
            with connect(pg.work, owner, "mdb_owner") as admin:
                admin.execute("GRANT USAGE ON SCHEMA public TO av_reference")
                admin.execute("GRANT SELECT ON ALL TABLES IN SCHEMA public TO av_reference")
        role, search_path = "av_reference", "pg_catalog, public"
    with connect(pg.work, owner, role) as reader, reader.transaction(force_rollback=True):
        reader.execute("SET TRANSACTION READ ONLY")
        reader.execute("SET LOCAL search_path = " + search_path)
        reader.execute("SELECT set_config('statement_timeout', %s, true)", (str(int(timeout*1000)),))
        with reader.cursor(name="answer") as cur:
            cur.execute(query)
            return [tuple(map(freeze, row)) for row in cur]


class LiveScore:
    def __init__(self, pg, timeout):
        self.pg, self.timeout = pg, timeout
        self.gold = references(pg.bundle)
        with connect(pg.work, "postgres", "mdb_owner") as admin:
            admin.execute("CREATE ROLE av_reference LOGIN NOSUPERUSER NOINHERIT")
            admin.execute("ALTER ROLE av_reference SET default_transaction_read_only = on")

    @lru_cache(maxsize=512)
    def reference(self, qid):
        owner, sql, _ = self.gold[qid]
        try:
            return pg_rows(self.pg, owner, None, sql, self.timeout)
        except (psycopg.errors.QueryCanceled, psycopg.DataError, psycopg.ProgrammingError,
                psycopg.errors.ConfigurationLimitExceeded, UnicodeError, OverflowError):
            return None

    def score(self, qid, sql, owner, ctx):
        db, _, conditions = self.gold[qid]
        ordered = conditions["order"]
        expected = self.reference(qid)
        if expected is None:
            return None, ordered
        if not sql or db != owner or not ctx or db not in ctx.allowed:
            return 0, ordered
        try:
            actual = pg_rows(self.pg, db, ctx.allowed[db], sql, self.timeout)
        except (Rejected, psycopg.errors.QueryCanceled, psycopg.DataError, psycopg.ProgrammingError,
                psycopg.errors.ConfigurationLimitExceeded, UnicodeError, OverflowError):
            return 0, ordered
        return int(matches(expected, actual, ordered)), ordered
