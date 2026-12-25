import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from hybridlink import engine as h
from hybridlink.database_selection.catalog import CatalogIndex, documents


class HybridTests(unittest.TestCase):
    def test_spider_examples_ignore_nonfinite_cells_without_altering_the_catalog(self):
        from hybridlink.table_selection.prompt_v3 import SchemaPrompt

        rows = [dict(x=x, y="NaN") for x in (float("nan"), 0, float("inf"), -2.5, -float("inf"))]
        db = dict(table_names=["T"], column_names=[[0, "x"], [0, "y"]],
                  column_types=["real", "text"], sample_rows={"T": rows})
        clean, = h.spider_sample_catalog([db])
        self.assertTrue(np.isnan(rows[0]["x"]))
        self.assertEqual([r["x"] for r in clean["sample_rows"]["T"]], [None, 0, None, -2.5, None])
        schema = SchemaPrompt(clean)
        self.assertEqual(schema.columns["T", "x"][-1], [0, -2.5])
        self.assertEqual(schema.columns["T", "y"][-1], ["NaN"])
        for level, columns in (("table", None), ("column", [("T", "x"), ("T", "y")])):
            _, messages = schema.prepare(level, "find values", ["T"], columns=columns)
            h.api.verify_messages(messages)
            self.assertIn("0,-2.5", messages[-1]["content"])

    def test_original_selection_with_reused_database(self):
        sample=dict(db_id="a",table_names=["Orders"],column_names=[[-1,"*"],[0,"Id"],[0,"Title"]],
                    column_descriptions=["","","Title of item"],column_types=["","int","text"],
                    primary_keys=[1],foreign_keys=[])
        dbs=[dict(sample, db_id=x) for x in "abcde"]
        def encode(texts):
            return np.tile(np.array([1,0],dtype=np.float32),(len(texts),1))
        def answer(msg,names,*,attempt):
            return '["Orders"]' if names==["Orders"] else '["Orders.Title"]'
        docs=documents(dbs,{})
        index=CatalogIndex(docs,{k:encode([v for _,v in docs[k]]) for k in ('column','table','database')})
        self.addCleanup(index.close)
        bundle=SimpleNamespace(databases=dbs,knowledge={},name="BIRD")
        with ThreadPoolExecutor(max_workers=1) as owner:
            engine=h.Engine(bundle,index,encode,owner)
            chat=SimpleNamespace(select=lambda stage,*a,**kw:answer(*a,**kw))
            result=engine.predict(dict(question="find orders",external_knowledge=None),chat,db="a")
            self.assertEqual({c["column"] for c in result["schema_linking"]["final"]["columns"]},{"Id"})
            self.assertEqual(result["stage_outputs"]["removed_names"],["Orders.Title"])
            self.assertEqual(result["db_call_count"],0)
            self.assertEqual(result["stage_outputs"]["completed_tables"], ["Orders"])
            owner.submit(engine.close).result()

    def test_call_replay_and_transport(self):
        tokenizer=SimpleNamespace(apply_chat_template=lambda *a,**kw:[1]*9)
        ep=dict(model_id="qwen/qwen4-35b-a3b",name="PrimeIntellect | qwen/qwen4-35b-a3b",
                tag="primeintellect/flex",quantization="fp8",context_length=1048576,
                supported_parameters=[*h.PROFILE["generation_request"], "response_format",
                                      "reasoning_effort","max_tokens","seed"])
        calls=[]
        def model(body):
            calls.append(body)
            return dict(model=ep["model_id"],provider="PrimeIntellect",id="test",
                usage=dict(prompt_tokens=9,completion_tokens=2,total_tokens=11),
                choices=[dict(finish_reason="stop",message=dict(content='["T"]'))])
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                chat=h.Chat(h.PROFILE,ep,"link",h.PROFILE["seeds"][0],0,tokenizer,model,Path(tmp))
                result=chat.select("table",[dict(role="user",content="Test")],["T"],attempt=1)
                self.assertEqual(result,'["T"]')
                self.assertEqual(chat.requests[0]["stage"],"table.prediction")
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0]["max_tokens"],32768)
        self.assertEqual(calls[0]["response_format"]["json_schema"]["schema"]["items"]["enum"],["T"])
        self.assertEqual(calls[0]["provider"]["only"],["primeintellect/flex"])
        self.assertEqual(calls[0]["reasoning"]["effort"],"low")
