"""Offline generation adapter tests with synthetic schema and responses only."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tool.requests import WindowExceeded
from baseline.single_prompt.adapter import build
QUESTION = dict(id="hidden-question-id", question="What was bought?", external_knowledge="per-item")
DB = '{"relevant_database":"sales"}'
TABLE = '{"relevant_tables":["Purchases"]}'
STAR = '{"relevant_columns":{"Purchases":["*"]}}'


class Chat:
    max_input_length = 1_048_576

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def count_input_tokens(self, prompt):
        return len(prompt)

    def __call__(self, prompt, max_tokens=None, *, call=None):
        self.requests.append((call, max_tokens, prompt))
        answer = next(self.responses)
        if isinstance(answer, Exception):
            raise answer
        return answer


class TestLinking(unittest.TestCase):
    def setUp(self):
        dbs = {db: dict(db_id=db, table_names=["Purchases", "Buyers"],
                        column_names=[[-1, "*"], [0, "ItemCode"], [0, "Quantity"], [1, "BuyerCode"]],
                        column_types=["text"] * 4, column_descriptions=[""] * 4)
               for db in ("sales", "archive")}
        self.bundle = SimpleNamespace(
            name="LiveSQLBench", db_by_id=dbs, db_counts={db: 3 for db in dbs},
            summaries={db: f"Database: {db}\nTables: {db}-summary" for db in dbs},
            knowledge={db: [dict(knowledge=f"{db}-knowledge")] for db in dbs})
        self.tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text))

    def adapter(self, method="single_prompt", **kwargs):
        return build(method, self.bundle, tokenizer=self.tokenizer, **kwargs)

    def test_single_prompt_all_summaries_then_full_schema(self):
        chat = Chat(DB, '{"relevant_columns":{"Buyers":["BuyerCode"]}}')
        linker = self.adapter("single_prompt")
        result = linker.predict(QUESTION, chat)
        self.assertEqual(result["db_call_count"], 1)
        self.assertEqual(result["schema_linking"]["status"], "success")
        self.assertEqual([(call, cap) for call, cap, _ in chat.requests], [(0, 2048), (1, 2048)])
        first, second = (r[2] for r in chat.requests)
        for name in ("sales", "archive"):
            self.assertIn(name + "-summary", first)
            self.assertIn(name + "-knowledge", first)
        for field in ("sales-knowledge", "Quantity", "BuyerCode", "ItemCode"):
            self.assertIn(field, second)
        self.assertNotIn("archive-knowledge", second)
        self.assertNotIn('{"relevant_columns":{"Orders":["*"]', second)
        self.assertNotIn(QUESTION["id"], first + second)
        with self.assertRaises(ValueError):
            linker.predict(QUESTION, Chat(), "sales")

    def test_single_prompt_no_fallback_or_partial_schema(self):
        linker = self.adapter("single_prompt")
        for response in (WindowExceeded("summaries"), '{"relevant_database":"unknown"}'):
            result = linker.predict(QUESTION, Chat(response))
            self.assertEqual(result["db_call_count"], 1)
            self.assertEqual(result["database_selection"]["selected_db_ids"], [])
            self.assertEqual(result["schema_linking"]["status"], "not_run")
        result = linker.predict(QUESTION, Chat(DB, WindowExceeded("schema")))
        self.assertEqual(result["db_call_count"], 1)
        self.assertEqual(result["database_selection"]["selected_db_ids"], ["sales"])
        self.assertEqual(result["schema_linking"]["status"], "failed")
        self.assertEqual(result["schema_linking"]["message"], "schema")
