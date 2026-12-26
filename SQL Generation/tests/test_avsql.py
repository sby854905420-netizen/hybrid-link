import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]

from avsql.agent import Chat, generate
from avsql.database import database, sqlite_query, sqlite_reader
from avsql.guard import Rejected, validate
from avsql.prompt import Context, Renderer
from tool.protocol import PROFILE, SEEDS


class GuardTests(unittest.TestCase):
    def test_physical_names(self):
        for stmt in [
            "SELECT secret FROM t", "SELECT * FROM t", "SELECT t.* FROM t",
            "SELECT k FROM t WHERE secret=1", "SELECT k FROM t ORDER BY secret",
            "SELECT k FROM t WHERE EXISTS (SELECT secret FROM t)",
            "WITH v AS (SELECT secret FROM t) SELECT secret FROM v",
            "SELECT k FROM t UNION SELECT k FROM forbidden",
            "SELECT k FROM t; DELETE FROM t", "SELECT k FROM other.t",
            "SELECT name FROM sqlite_master", "PRAGMA table_info(t)",
            "SELECT k FROM t NATURAL JOIN u", "SELECT load_extension(k) FROM t",
        ]:
            with self.subTest(stmt=stmt), self.assertRaises(Rejected):
                validate(stmt, {"t": ("k",), "u": ("k",)}, "sqlite")

    def test_no_columns(self):
        for dialect in ("postgres", "sqlite"):
            validate("SELECT COUNT(*) FROM t", {"t": ()}, dialect)
            with self.assertRaises(Rejected):
                validate("SELECT t.secret FROM t", {"t": ()}, dialect)

    def test_dialects(self):
        validate('SELECT "Amount" FROM "Orders"', {"Orders": ("Amount",)}, "postgres")
        for q in ['SELECT amount FROM "Orders"', 'SELECT "Amount" FROM public."Orders"',
                  'SELECT pg_sleep(2) FROM "Orders"']:
            with self.assertRaises(Rejected):
                validate(q, {"Orders": ("Amount",)}, "postgres")
        allowed = {"DB.S.Orders": ("Amount",)}
        validate('SELECT "Amount" FROM DB.S."Orders"', allowed, "snowflake")
        for q in ['SELECT "Amount" FROM OTHER.S."Orders"', 'SELECT "hidden" FROM DB.S."Orders"',
                  'SELECT "Amount" FROM "Orders"']:
            with self.assertRaises(Rejected):
                validate(q, allowed, "snowflake")

    def test_frozen_input(self):
        bundle = SimpleNamespace(
            dialect="sqlite", knowledge={"a": [{"knowledge": "Use k and secret"}],
                                         "b": [{"knowledge": "wrong database"}]},
            databases=[dict(db_id="a", table_names=["t", "hidden"],
                            column_names=[[0, "k"], [0, "secret"], [1, "other"]],
                            column_types=["TEXT"] * 3, column_descriptions=["identifier", "", ""])])
        renderer = Renderer(bundle)
        q = dict(id="q", question="Count rows", external_knowledge="Use k")
        table = dict(db_id="a", table="t")
        final = dict(tables=[table], columns=[dict(table, column="k")])
        p = dict(id="q", sql_dialect="sqlite", database_selection=dict(status="not_supported"),
                 schema_linking=dict(final=final, intermediate="hidden"))
        ctx = renderer.render(q, p)
        self.assertEqual(ctx.allowed, {"a": {"t": ("k",)}})
        for word in ("secret", "wrong database", "hidden"):
            self.assertNotIn(word, ctx.text)
        self.assertIn("Hint or external document", ctx.text)
        self.assertIn("External knowledge for database a", ctx.text)
        q["external_knowledge"] = None
        self.assertNotIn("Hint or external document", renderer.render(q, p).text)
        final["tables"] = []
        with self.assertRaises(ValueError):
            renderer.render(q, p)
        final["columns"] = []
        self.assertIsNone(renderer.render(q, p))


class AgentTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "test.sqlite"
        conn = sqlite3.connect(self.path)
        conn.executescript("CREATE TABLE t(k TEXT, secret TEXT);"
                           "INSERT INTO t VALUES('red', 'hidden'),('blue', 'hidden');")
        conn.close()
        self.tables = {"t": ("k",)}
        self.ctx = Context("Only t.k", {"a": self.tables, "b": self.tables}, "sqlite")

    def test_sqlite(self):
        with sqlite_reader(self.path, self.tables) as conn:
            for stmt in ["SELECT secret FROM t", "DELETE FROM t", "SELECT * FROM t",
                         "SELECT name FROM sqlite_master"]:
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(stmt)
        q = "WITH v AS (SELECT DISTINCT k FROM t) SELECT COUNT(*) FROM v"
        self.assertEqual(sqlite_query(self.path, self.tables, q, collect=True), [(2,)])

    def test_feedback_and_lock(self):
        responses = iter(["-- database: a\nSELECT secret FROM t",
                          "-- database: a\nSELECT k FROM t", "Count rows",
                          "-- database: b\nSELECT k FROM t", "SELECT COUNT(*) FROM t",
                          "SELECT secret FROM t"])
        stages, executed = [], []

        def chat(stage, text):
            stages.append(stage)
            if stage == "plan":
                self.assertIn("red", text)
                self.assertNotIn("hidden", text)
            return next(responses)

        def execute(owner, tables, stmt):
            executed.append((owner, stmt))
            return sqlite_query(self.path, tables, stmt)

        outcome = generate(self.ctx, chat, execute)
        self.assertEqual(stages, ["view", "view", "plan", "generate", "generate", "review"])
        self.assertEqual(executed, [("a", "SELECT k FROM t"), ("a", "SELECT COUNT(*) FROM t")])
        self.assertEqual(outcome["sql"], "SELECT COUNT(*) FROM t")
        self.assertEqual(outcome["db_id"], "a")
        self.assertFalse(outcome["trace"][-1]["accepted"])

    def test_static_and_empty(self):
        answers = iter(["-- database: b\nSELECT k FROM t", "plan", "SELECT k FROM t",
                        "SELECT COUNT(*) FROM t"])
        model = lambda *_: next(answers)
        self.assertEqual(generate(None, model, None)["status"], "empty_schema")
        outcome = generate(self.ctx, model, None)
        self.assertEqual(outcome["status"], "static_only")
        self.assertEqual(outcome["sql"], "SELECT COUNT(*) FROM t")

    def test_usage_and_replay(self):
        profile = PROFILE["generation_request"]
        ep = dict(model_id=profile["model"], tag=profile["provider"]["only"][0],
                  quantization="fp8", context_length=10000, name="test",
                  supported_parameters=[*profile, "max_tokens", "reasoning_effort", "seed"])
        sent = []

        def transport(body):
            sent.append(body)
            return dict(id="request", model=profile["model"], provider="PrimeIntellect",
                        usage=dict(prompt_tokens=5, completion_tokens=3),
                        choices=[dict(finish_reason="stop", message=dict(content="KEEP"))])
        tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: [1, 2])
        for _ in range(2):
            chat = Chat(ep, tokenizer, transport, self.path.parent, SEEDS[0], 0, 8192)
            for stage in ["view", "plan", "generate", "review"]:
                self.assertEqual(chat(stage, stage), "KEEP")
            self.assertEqual(sum(e["input_tokens"] for e in chat.events), 20)
            self.assertEqual(sum(e["output_tokens"] for e in chat.events), 12)
        self.assertEqual(len(sent), 4)
        self.assertEqual(sent[0]["reasoning"], {"effort": "low"})
        self.assertEqual(sent[0]["model"], "qwen/qwen4-35b-a3b")


@unittest.skipUnless(os.environ.get("AVSQL_TEST_PG") == "1", "Needs PostgreSQL local socket")
class PostgresTests(unittest.TestCase):
    def test_projected_views(self):
        import psycopg
        from tool.cohort import cohort
        from baseline.autolink.database.cluster import connect
        with database(cohort("LiveSQLBench")) as execute:
            db = "solar_panel_large"
            tables = {"plants": ("sitekey",)}
            data = execute(db, tables, "SELECT COUNT(*) FROM plants")
            self.assertEqual(json.loads(data)["sample"], [[939]])
            data = execute(db, tables, """
                SELECT j.key, jsonb_typeof(j.value)
                FROM plants p, jsonb_each(jsonb_build_object('site', btrim(p.sitekey))) AS j
                WHERE p.sitekey IS NOT NULL LIMIT 1
            """)
            self.assertEqual(json.loads(data)["sample"], [["site", "string"]])
            with self.assertRaises(Rejected):
                execute(db, tables, "SELECT sitelabel FROM plants")
            with self.assertRaises(Rejected):
                execute(db, tables, "SELECT btrim(sitelabel) FROM plants")
            for q in ["SELECT sitelabel FROM av_visible.plants", "SELECT sitekey FROM public.plants",
                      "SELECT btrim(sitelabel) FROM av_visible.plants",
                      "SELECT jsonb_agg(sitelabel) FROM public.plants"]:
                with connect(execute.work, db, "av_reader") as conn, self.assertRaises(psycopg.Error):
                    conn.execute(q)
            execute.prepare(db, {"plants": ()})
            with connect(execute.work, db, "av_reader") as conn, self.assertRaises(psycopg.errors.UndefinedColumn):
                conn.execute("SELECT sitekey FROM av_visible.plants")
