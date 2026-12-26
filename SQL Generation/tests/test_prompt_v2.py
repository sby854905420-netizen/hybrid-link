from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]

from avsql.agent import generate
from avsql.guard import validate
from avsql.prompt import Context, Renderer
from avsql.stages import message, NO_RESULTS
from export_prompts import DATASETS, OUTPUT, document, templates


class PromptTests(unittest.TestCase):
    def test_four_dataset_exports(self):
        for ds in DATASETS:
            with self.subTest(dataset=ds):
                self.assertEqual((OUTPUT / (ds + ".md")).read_text(encoding="utf-8"), document(ds))
                view, plan, final, review = templates(ds)
                for text in (view, plan, final, review):
                    self.assertEqual("Use SQLite syntax" in text, ds in ("BIRD", "MMQA"))
                    self.assertEqual("Use Snowflake syntax" in text, ds == "Spider2")
                    self.assertEqual("Use PostgreSQL syntax" in text, ds == "LiveSQLBench")
                    self.assertEqual("Hint or external document" in text, ds in ("BIRD", "Spider2"))
                    self.assertEqual("External knowledge" in text, ds == "LiveSQLBench")
                    self.assertEqual("## JSON field" in text, ds == "LiveSQLBench")
                    self.assertEqual("## Primary and foreign keys" in text, ds != "Spider2")
                    self.assertEqual("Static checks only" in text, ds == "Spider2")
                    self.assertEqual('"{database_id}"."{schema}"."{table}"' in text, ds == "Spider2")
                self.assertNotIn("Locked database", view)
                self.assertIn("Locked database", plan)
                self.assertNotIn("```sql", plan)
                self.assertNotIn("{plan}", plan)
                self.assertIn("{plan}", final)
                self.assertNotIn("{generate_sql}", final)
                self.assertIn("{generate_sql}", review)
                self.assertIn("exactly KEEP", review)

    def test_metadata_cannot_extend_scope(self):
        db = dict(db_id="shop", table_names=["orders", "other"],
                  column_names=[[0, "code"], [0, "private_key"], [1, "secret"]],
                  column_types=["text", "jsonb", "text"], column_descriptions=["", {}, ""],
                  primary_keys=[[0, 1]], foreign_keys=[[0, 2]])
        b = SimpleNamespace(dialect="postgres", databases=[db], knowledge={})
        table = dict(db_id="shop", table="orders")
        final = dict(tables=[table],columns=[dict(table,column="code")])
        p = dict(id="q",sql_dialect="postgres",database_selection=dict(status="success",selected_db_ids=["shop"]),
                 schema_linking=dict(final=final))
        ctx=Renderer(b).render(dict(id="q",question="Count rows",external_knowledge="  "),p)
        self.assertEqual(ctx.allowed, {"shop":{"orders":("code",)}})
        for token in ("private_key","secret","other","Primary key","Foreign key","JSON","Column meanings",
                      "Hint or external document","External knowledge"):
            self.assertNotIn(token, ctx.text)

    def test_message_matches_real_flow_and_retry(self):
        ctx=Context("scope", {"db":{"t":("k",)}}, "sqlite")
        messages=[]
        answers=iter(["SELECT missing FROM t", "SELECT k FROM t", "Read k", "SELECT k FROM t","KEEP"])
        def chat(stage,text):
            messages.append(text)
            return next(answers)
        result=generate(ctx,chat,None)
        self.assertEqual(result["status"], "static_only")
        self.assertEqual(messages[0],message(ctx,"view",static=True))
        self.assertIn("Rejected attempt:",messages[1])
        self.assertNotIn("Rejected attempt:",messages[2])
        self.assertIn(NO_RESULTS,messages[2])
        self.assertIn("Plan:\nRead k",messages[3])
        self.assertIn("generate SQL:\nSELECT k FROM t",messages[4])
        self.assertTrue(result["trace"][-1]["kept"])

    def test_failed_probe_has_no_observation_or_lock(self):
        ctx=Context("scope", {"db":{"t":("k",)}}, "sqlite")
        prompts={}
        replies=iter(["SELECT missing FROM t", "Read k", "SELECT k FROM t","KEEP"])
        def chat(stage,text):
            prompts[stage]=text
            return next(replies)
        generate(ctx,chat,lambda *args: "sample",attempts=1)
        for key in ("plan","generate"):
            self.assertNotIn("Locked database",prompts[key])
            self.assertNotIn("Observation:",prompts[key])
        self.assertIn("Locked database: db",prompts["review"])
        self.assertIn("Observation:\nsample",prompts["review"])

    def test_recommended_dialect_expressions_pass_guard(self):
        for dialect,table,expr in [
            ("sqlite",'"t"',"""strftime('%Y', "d"), julianday("d"), CAST("n" AS REAL) / 2"""),
            ("postgres",'"t"',"""DATE_TRUNC('month', "d"), EXTRACT(YEAR FROM "d"),
                                ROUND(CAST("n" AS numeric), 2), "v" -> 'k', "v" ->> 'k'"""),
            ("snowflake",'"DB"."S"."t"',"""DATEADD(day, 1, "d"), DATEDIFF(day, "d", "d"), "v":k::STRING"""),
        ]:
            with self.subTest(dialect=dialect):
                validate(f"SELECT {expr} FROM {table}",{table.replace('"',''):("d","n","v")},dialect)
