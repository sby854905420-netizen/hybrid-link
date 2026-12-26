"""Validate function compatibility without changing a single physical permission."""
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]

from avsql.guard import Rejected, validate
from avsql.database import sqlite_query, sqlite_reader


class FunctionTests(unittest.TestCase):
    def check_scope(self, dialect, tables, good, bad):
        for sql in good:
            with self.subTest(query=sql):
                validate(sql, tables, dialect)
        for sql in bad:
            with self.subTest(query=sql), self.assertRaises(Rejected):
                validate(sql, tables, dialect)

    def test_postgres_analytics(self):
        self.check_scope("postgres", {"t": ("s","n","payload","d")}, [
            "SELECT btrim(s), regexp_match(s, '[a-z]+'), lpad(s, 3, '0') FROM t",
            "SELECT jsonb_typeof(payload), payload #>> '{name}', payload @> '{}'::jsonb FROM t",
            "SELECT t.payload -> 'sessions' -> t.s ->> 'date' FROM t",
            "SELECT jsonb_build_object('key', s), jsonb_path_query_first(payload,'$.a') FROM t",
            "SELECT jsonb_object_agg(s, payload), bool_or(n > 0), jsonb_agg(payload) FROM t",
            "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY n), corr(n,n) FROM t",
            "SELECT age(d), to_date(s, 'YYYY'), to_number(s, '99'), width_bucket(n,0,50,5) FROM t",
            "WITH x AS (SELECT payload FROM t) SELECT jsonb_array_length(payload) FROM x",
        ], [
            "SELECT btrim(secret) FROM t",
            "SELECT jsonb_typeof(x.secret) FROM t x",
            "SELECT t.secret -> 'sessions' -> t.s ->> 'date' FROM t",
            "SELECT t.payload -> 'sessions' -> t.secret ->> 'date' FROM t",
            "SELECT other.payload -> 'sessions' -> t.s ->> 'date' FROM t",
            "SELECT other.btrim(s) FROM t",
            "SELECT jsonb_build_object('k', (SELECT s FROM other)) FROM t",
            "SELECT jsonb_agg(payload ORDER BY secret) FROM t",
            "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY secret) FROM t",
            "SELECT corr(n,n) FILTER (WHERE secret = 1) FROM t",
            "SELECT pg_read_file(s) FROM t", "SELECT current_setting(s) FROM t",
            "SELECT pg_sleep(n) FROM t", "SELECT unknown_function(n) FROM t",
            "SELECT btrim(s) FROM public.t", "SELECT jsonb_typeof(payload) FROM pg_catalog.pg_class",
            "SELECT s FROM t JOIN other ON btrim(t.s)=other.s",
            "SELECT printf(s) FROM t", "SELECT btrim(s) FROM t; SELECT n FROM t",
        ])

    def test_postgres_derived_rows(self):
        self.check_scope("postgres", {"t":("payload","items")}, [
            "SELECT j.key, j.value FROM t, jsonb_each(t.payload) AS j",
            "SELECT j.k, j.v FROM t CROSS JOIN LATERAL jsonb_each_text(t.payload) j(k,v)",
            "SELECT j.value FROM t, jsonb_array_elements(payload) j",
            "SELECT j.v FROM t, unnest(t.items) j(v)",
        ], [
            "SELECT j.key FROM t, jsonb_each(t.secret) AS j",
            "SELECT j.key FROM t, LATERAL jsonb_each(secret) AS j",
            "SELECT j.secret FROM t, jsonb_each(t.payload) AS j",
            "SELECT j.key FROM t, other.jsonb_each(t.payload) AS j",
            "SELECT j.key FROM t, jsonb_each((SELECT payload FROM other)) AS j",
            "SELECT j.key FROM t, jsonb_each((SELECT secret FROM t)) AS j",
            "SELECT j.k FROM t, unnest(t.secret) j(k)",
            "SELECT j.k FROM t, unknown_rows(t.payload) j(k)",
            "SELECT j.key FROM jsonb_each('{}'::jsonb) j",
        ])

    def test_snowflake_static(self):
        self.check_scope("snowflake", {"DB.S.T":("PAYLOAD","D","N","POINT")}, [
            "SELECT TO_TIMESTAMP_NTZ(d), DATE_FROM_PARTS(2024,1,1), TRY_TO_TIMESTAMP(d) FROM DB.S.T",
            "SELECT ST_DISTANCE(point, ST_POINT(n,n)), ST_CONTAINS(point,point) FROM DB.S.T",
            "SELECT f.value FROM DB.S.T t, LATERAL FLATTEN(input => t.payload) f",
            "SELECT f.value FROM DB.S.T t, TABLE(FLATTEN(input => t.payload)) f",
            "SELECT PARSE_JSON(payload):name::STRING FROM DB.S.T",
            "SELECT MAX_BY(n,d) FROM DB.S.T",
        ], [
            "SELECT TO_TIMESTAMP_NTZ(secret) FROM DB.S.T",
            "SELECT f.value FROM DB.S.T t, LATERAL FLATTEN(input => t.secret) f",
            "SELECT f.value FROM DB.S.T t, TABLE(FLATTEN(input => t.secret)) f",
            "SELECT PARSE_JSON(payload) FROM OTHER.S.T",
            "SELECT ST_POINT(n, (SELECT n FROM DB.S.OTHER)) FROM DB.S.T",
            "SELECT CURRENT_USER() FROM DB.S.T", "SELECT JSONB_TYPEOF(payload) FROM DB.S.T",
        ])

    def test_sqlite_dialect_feedback(self):
        for expr, suggestion in [("YEAR(d)", "strftime"), ("LEFT(d,1)", "substr"),
                                 ("RIGHT(d,1)", "substr"), ("LPAD(d,3,'0')", "printf")]:
            with self.subTest(expr=expr), self.assertRaisesRegex(Rejected, suggestion):
                validate(f"SELECT {expr} FROM t", {"t": ("d",)}, "sqlite")
        with self.assertRaises(Rejected):
            validate("SELECT count(*) FROM t", {"t": ("d",)}, "unknown")

    def test_sqlite_authorizer_and_functions(self):
        with TemporaryDirectory() as root:
            path=Path(root)/"db.sqlite"
            conn=sqlite3.connect(path)
            conn.executescript("""CREATE TABLE t(s TEXT, n INTEGER, secret TEXT);
                INSERT INTO t VALUES ('A', 5, 'private');
                CREATE TABLE other(s TEXT);""")
            conn.close()
            tables={"t": ("s","n")}
            query="""SELECT printf('%02d',n), typeof(n), hex(s), char(66),
                            s = 'a' COLLATE NOCASE, json_extract(json_object('n',n),'$.n')
                     FROM t"""
            self.assertEqual(sqlite_query(path,tables,query,collect=True), [("05","integer","41","B",1,5)])
            self.check_scope("sqlite",tables,[],[
                "SELECT printf('%s',secret) FROM t", "SELECT typeof(secret) FROM t",
                "SELECT hex((SELECT s FROM other)) FROM t", "SELECT load_extension(s) FROM t",
                "SELECT readfile(s) FROM t", "SELECT jsonb_each(s) FROM t",
                "SELECT sqlite_version() FROM t", "SELECT btrim(s) FROM t",
                "SELECT * FROM pragma_table_info('t')", "SELECT s FROM t ORDER BY secret COLLATE NOCASE",
            ])
            with sqlite_reader(path,tables) as reader:
                for sql in ("SELECT printf('%s',secret) FROM t", "SELECT hex(s) FROM other",
                            "SELECT sqlite_version() FROM t"):
                    with self.subTest(query=sql), self.assertRaises(sqlite3.DatabaseError):
                        reader.execute(sql)
