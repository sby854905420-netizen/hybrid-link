import json
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch

from evaluation.tests.test_q4_agents import ROW, bundle, catalog, build, encode, FlatMock
from tool.recover_generation import clean_explorer, record_sql, plain_sql_error


class TurnTests(TestCase):
    def test_bad_sql_is_feedback_not_repair(self):
        invalid = "SELECT missing FROM alpha.orders"
        tool = Mock(return_value="SQL error: missing column \x1b[4mmissing\x1b[0m")
        messages = []
        class Chat:
            method, seed, index, calls = "autolink", 3, 5, 0
            def __call__(self, history, max_tokens):
                messages.append(history[-1]["content"])
                self.requests.append(dict(call=self.calls,status="success"))
                self.calls += 1
                return '@sql_execution(query="' + invalid + '")' if self.calls == 1 else "@stop()"
        chat = Chat()
        chat.requests = []
        with TemporaryDirectory() as d, patch.dict(sys.modules, {"faiss": SimpleNamespace(IndexFlatL2=FlatMock)}):
            chat.folder = Path(d)
            b = bundle(catalog("alpha",2))
            with clean_explorer(lambda _: nullcontext(tool),b) as execute:
                agent = build("autolink",b,encode,explorer=execute)
                record_sql(lambda _,a,q,c,s:a.predict(q,c),b,agent,ROW,chat,None)
            event, = json.loads((chat.folder/"sql-turns.json").read_text())["calls"]
        tool.assert_called_once_with(invalid)
        self.assertEqual(len(messages),2)
        self.assertIn(invalid,messages[-1])
        self.assertIn("SQL error: missing column missing",messages[-1])
        self.assertEqual(event,dict(turn=1,query=invalid,status="failed",error="SQL error: missing column missing",
                                    next_turn_observed=True))

    def test_success_and_infrastructure_error(self):
        self.assertEqual(plain_sql_error("query result"),"query result")
        with clean_explorer(lambda _:nullcontext(Mock(side_effect=ConnectionError)),None) as run:
            with self.assertRaises(ConnectionError):
                run("SELECT x FROM alpha.orders")
