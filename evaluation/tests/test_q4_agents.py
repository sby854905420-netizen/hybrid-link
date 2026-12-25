"""Synthetic-only contracts, with optional integration against a pinned checkout."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from baseline.autolink.q4_agents import build
from tool.requests import WindowExceeded


ROW = dict(id="NEVER_INCLUDE_ME", question="Which orders?", external_knowledge="Evidence sample.")


def catalog(db, count):
    return dict(db_id=db, table_names=["orders"], column_names=[[0, f"c{i}"] for i in range(count)],
                column_types=["text"] * count, column_descriptions=[""] * count)


def bundle(*databases):
    return SimpleNamespace(databases=databases, dialect="sqlite", knowledge={})


def encode(texts):
    return np.ones((len(texts), 1), dtype=np.float32)


class Chat:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.requests = []

    def __call__(self, messages, max_tokens):
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        self.requests.append((str(messages), max_tokens))
        return answer


class FlatMock:
    """Small stand-in to keep adapter tests independent of optional native libs."""
    def __init__(self, dim):
        self.dim = dim

    def add(self, vectors):
        self.vectors = vectors
        self.ntotal = len(vectors)

    def search(self, query, k):
        scores = ((self.vectors - query) ** 2).sum(axis=1)
        order = np.argsort(scores, kind="stable")[:k]
        return scores[order][None, :], order[None, :]


class AutoTests(unittest.TestCase):
    def setUp(self):
        if not importlib.util.find_spec("faiss"):
            stub = patch.dict(sys.modules, {"faiss": SimpleNamespace(IndexFlatL2=FlatMock)})
            stub.start()
            self.addCleanup(stub.stop)

    def test_needs_explorer_even_before_encoding(self):
        with self.assertRaisesRegex(ValueError, "SQL explorer"):
            build("autolink", bundle(catalog("alpha", 2)), self.fail)

    def test_global_calls_and_reusable_index(self):
        encoder = Mock(side_effect=encode)
        explore = Mock(return_value="not a recalled column")
        b = bundle(catalog("alpha", 70), catalog("beta", 70))
        agent = build("autolink", b, encoder, explorer=explore)
        action = '@schema_retrieval(table="beta.orders", column="c69", description="total")'
        chat = Chat('@sql_execution(query="SELECT 1")', *([action] * 9))
        first = agent.predict(ROW, chat)
        self.assertEqual(first["db_call_count"], 0)
        self.assertEqual(first["database_selection"]["status"], "not_supported")
        self.assertEqual(len(first["stage_outputs"]["initial_columns"]), 100)
        self.assertEqual(len(first["schema_linking"]["final"]["columns"]), 127)
        self.assertEqual(len(chat.requests), 10)
        self.assertTrue(all(limit is None for _, limit in chat.requests))
        self.assertIn("10 turns", chat.requests[0][0])
        self.assertIn("Evidence sample.", chat.requests[0][0])
        self.assertIn("not a recalled column", chat.requests[-1][0])
        self.assertNotIn(ROW["id"], str(chat.requests))
        explore.assert_called_once_with("SELECT 1")
        next_result = agent.predict(ROW, Chat("@stop()"))
        self.assertEqual(len(next_result["schema_linking"]["final"]["columns"]), 100)
        self.assertEqual(sum(len(call.args[0]) > 1 for call in encoder.call_args_list), 1)

    def test_key_additions_are_only_limited_by_total_available(self):
        data = catalog("alpha", 204)
        for i in range(100, 204):
            data["column_names"][i][1] = f"id{i}"
        agent = build("autolink", bundle(data), encode, explorer=self.fail)
        result = agent.predict(ROW, Chat("@stop()"))
        self.assertEqual(len(result["stage_outputs"]["expanded_columns"]), 204)

    def test_bad_output_and_infrastructure_failures(self):
        agent = build("autolink", bundle(catalog("alpha", 2)), encode, explorer=self.fail)
        for answer in ("no tool", WindowExceeded("excess length")):
            result = agent.predict(ROW, Chat(answer))
            self.assertEqual(result["schema_linking"]["status"], "partial")
        with self.assertRaises(ConnectionError):
            agent.predict(ROW, Chat(ConnectionError()))


class SourceChecks(unittest.TestCase):
    def test_missing_or_mismatched_linkalign_is_blocked_before_encoding(self):
        with patch.dict(os.environ, LINKALIGN_ROOT=""):
            with self.assertRaisesRegex(RuntimeError, "LINKALIGN_ROOT"):
                build("link", bundle(catalog("alpha", 1)), self.fail)
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, LINKALIGN_ROOT=root):
            prompts = Path(root, "prompts")
            prompts.mkdir()
            (prompts / "AgentPromptStore.py").write_text("raise AssertionError('must never run')")
            with self.assertRaisesRegex(RuntimeError, "Wrong LinkAlign revision"):
                build("link", bundle(catalog("alpha", 1)), self.fail)


@unittest.skipUnless(importlib.util.find_spec("llama_index"), "requires llama-index-core")
class LinkTests(unittest.TestCase):
    def test_localization_and_small_database(self):
        b = bundle(catalog("alpha", 90), catalog("beta", 10))
        # The final 20 positions win the first LlamaIndex retrieval tie.
        b.knowledge = {"alpha": [dict(knowledge="Alpha hint")]}
        agent = build("link", b, encode)
        chat = Chat(*(["alpha"] * 9))
        result = agent.predict(ROW, chat)
        self.assertEqual(result["db_call_count"], 9)
        self.assertEqual(result["database_selection"]["selected_db_ids"], ["alpha"])
        self.assertEqual(len(result["schema_linking"]["final"]["columns"]), 90)
        self.assertTrue(all(limit == 4096 for _, limit in chat.requests))
        self.assertIn("Evidence sample.", chat.requests[0][0])
        self.assertIn("Alpha hint", chat.requests[-1][0])
        self.assertNotIn(ROW["id"], str(chat.requests))

    def test_author_reserve_seed_and_post_retrieval(self):
        agent = build("link", bundle(catalog("alpha", 91)), encode)
        remove = json.dumps([f"orders.c{i}" for i in range(91)])
        replies = ["alpha"] * 9 + ["analysis"] * 4 + [remove, "judge", "annotator"]
        first = agent.predict(ROW, Chat(*replies))
        second = agent.predict(ROW, Chat(*replies))
        self.assertEqual(first["schema_linking"], second["schema_linking"])
        columns = first["schema_linking"]["final"]["columns"]
        self.assertEqual(len(columns), 50 + 2 * 5)
        reserved = np.random.RandomState(42).choice(91, 50, replace=False)
        self.assertEqual([c["column"] for c in columns[:50]], [f"c{i}" for i in reserved])

    def test_large_db_retrieval_and_two_filter_passes(self):
        agent = build("link", bundle(catalog("alpha", 251)), encode)
        chat = Chat(*(["alpha"] * 9 + ["[]"] * 18))
        result = agent.predict(ROW, chat)
        self.assertEqual(len(result["schema_linking"]["final"]["columns"]), 4 * 40 + 2 * 10)
        self.assertEqual(len(chat.requests), 9 + 2 * 3 + 2 * 5 + 2)

    def test_no_gold_fallback_or_resampling(self):
        agent = build("link", bundle(catalog("alpha", 95)), encode)
        no_db = agent.predict(ROW, Chat(*(["unknown"] * 9)))
        self.assertEqual(no_db["database_selection"]["status"], "validation_error")
        overflow = agent.predict(ROW, Chat(*(["alpha"] * 9), WindowExceeded("too long")))
        self.assertEqual(overflow["db_call_count"], 9)
        self.assertEqual(overflow["database_selection"]["selected_db_ids"], ["alpha"])
        self.assertEqual(overflow["schema_linking"]["status"], "context_exceeded")
        with self.assertRaises(ConnectionError):
            agent.predict(ROW, Chat(ConnectionError()))


if __name__ == "__main__":
    unittest.main()
