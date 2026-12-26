import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from hybridlink import engine as h
from hybridlink.database_selection.catalog import CatalogIndex, documents


class HybridTests(unittest.TestCase):
    def test_table_retrieval_limit_before_union_and_expansion(self):
        from hybridlink.table_selection.retrieval import TableIndex

        index = TableIndex.__new__(TableIndex)
        index.names = [f"T{i}" for i in range(40)]
        index.edges = [("T35", "id", "T36", "ref"), ("T36", "id", "T37", "ref")]
        scores = np.arange(40, 0, -1, dtype=float)
        def channels(text, vector):
            if text == "hint":
                return np.zeros(40), np.roll(scores, 27), scores
            return scores, np.roll(scores, 9), np.roll(scores, 18)
        index.channels = channels
        queries = [("question", None), ("hint", None)]
        self.assertEqual(set(index.candidates(queries)), set(index.names[:37]))
        historical = {f"T{start+i}" for start in (0, 9, 18, 27) for i in range(5)}
        self.assertEqual(set(index.candidates(queries, limit=5)), historical)

    def test_column_limit_per_table_and_channel_excludes_keys(self):

        index = h.ColumnIndex.__new__(h.ColumnIndex)
        tables = {t: [(t, str(i)) for i in range(65)] for t in ("A", "B")}
        index.schema = SimpleNamespace(tables=tables, edges=[])
        index.primary = {(t, "32") for t in tables}
        index.positions = {key: i for i, key in enumerate(tables["A"] + tables["B"])}
        scores = np.tile(np.arange(65, dtype=float), 2)
        index.vectors = scores[:, None]
        index.search = lambda text: 65 - scores
        queries = [("question", np.ones(1))]
        for kwargs, k in [({}, 30), (dict(limit=10), 10)]:
            expected = index.primary | {(t, str(i)) for t in tables for i in range(65)
                                        if i < k or i >= 65 - k}
            self.assertEqual(set(index.candidates(list(tables), queries, **kwargs)), expected)

    def test_column_review_with_and_without_evidence(self):
        from hybridlink.table_selection.prompt_v3 import SchemaPrompt

        schema = SchemaPrompt(dict(table_names=["Orders"],
                                   column_names=[[0, "Amount"], [0, "Tax"]]))
        question = "Rank orders by Amount."
        for hint, knowledge in [("", []), ("Use Orders.Tax.", []),
                                ("", [dict(knowledge="Tax", definition="Use Orders.Tax.")])]:
            with self.subTest(hint=hint, knowledge=knowledge):
                names, messages = schema.prepare("column", question, ["Orders"],
                    columns=[("Orders", "Amount"), ("Orders", "Tax")],
                    hint=hint, knowledge=knowledge)
                system, user = [m["content"] for m in messages]
                self.assertEqual(names, ["Orders.Amount", "Orders.Tax", "Orders.*"])
                self.assertIn("Identify and remove candidate columns that are clearly unnecessary", system)
                self.assertIn("Preserve candidates whose relevance remains uncertain", system)
                self.assertEqual("## Hint" in user, bool(hint or knowledge))
                self.assertEqual("Knowledge Name|Description|Definition" in user, bool(knowledge))
                self.assertEqual(user.count("Use Orders.Tax."), int(bool(hint or knowledge)))
                self.assertIn("Use Table.* only when every candidate column in that table can be safely removed.", system)
                self.assertNotIn("key completion", (system + user).lower())
                self.assertNotIn("restored later", (system + user).lower())
                self.assertIn("both sides of join relationships and intermediate tables", system)
                self.assertIn("column names to remove", user)
                self.assertIn('Use "Table.*" for all candidate columns of a table.', user)
                _, table = schema.prepare("table", question, ["Orders"], hint=hint, knowledge=knowledge)
                selection, request = [m["content"] for m in table]
                self.assertEqual(request.split("## Output")[0], user.split("## Output")[0])
                self.assertNotIn("Review removal decisions", selection)
                self.assertIn("Identify and select all candidate tables", selection)
                self.assertIn("Missing necessary tables is more harmful than including unnecessary tables.", selection)
                self.assertIn("Include intermediate tables required to maintain complete join paths.", selection)
                self.assertNotIn("added later", (selection + request).lower())
                self.assertIn("selected table names", request)
                self.assertNotIn("Table.*", request)
                for text in (selection, system):
                    self.assertEqual("hint" in text.lower(), bool(hint or knowledge))
                    self.assertEqual("Interpret relevant hints." in text, bool(hint or knowledge))
                    for term in ("derived values", "implicit filtering conditions", "Aggregations, grouping",
                                 "counting, and distinct operations", "Sorting, ranking", "Intermediate calculations",
                                 "Record existence", "sample values"):
                        self.assertIn(term, text)

    def test_selection_examples_are_valid_json_and_outside_candidate_data(self):
        from hybridlink.selection_prompt import parse_selected
        from hybridlink.table_selection.prompt_v3 import SchemaPrompt

        schema = SchemaPrompt(dict(table_names=["T"], column_names=[[0, "amount"]]))
        for level, columns, example in [
            ("table", None, ["Customers", "Orders"]),
            ("column", [("T", "amount")], ["Orders.InternalNote", "AuditLog.*"]),
        ]:
            names, messages = schema.prepare(level, "Find amounts.", ["T"], columns=columns)
            inputs, output = messages[1]["content"].rsplit("## Output", 1)
            self.assertNotIn("Orders", inputs)
            self.assertIn("double-quoted string", output)
            raw, empty = [line for line in output.splitlines() if line.startswith("[")]
            self.assertEqual(parse_selected(raw, example), example)
            self.assertEqual(parse_selected(empty, names), [])
            with self.assertRaises(ValueError):
                parse_selected(raw, names)

    def test_json_layout_uses_only_visible_columns_and_field_paths(self):
        from hybridlink.table_selection.prompt_v3 import SchemaPrompt

        schema = SchemaPrompt(dict(table_names=["T"],
            column_names=[[0, "id"], [0, "doc"], [0, "data"]],
            column_types=["integer", "jsonb", "json"],
            column_descriptions=["", "", {"fields_meaning": {"name": "Display name"}}]))
        for count in (1, 2, 3):
            _, messages = schema.prepare("column", "Find names.", ["T"],
                columns=list(schema.columns)[:count], knowledge=[dict(definition="Use T.data.")])
            system, user = [m["content"] for m in messages]
            self.assertEqual("JSON Sample Value" in user, count >= 2)
            self.assertEqual("or nested field paths" in user, count >= 2)
            self.assertEqual("Nested Field Path" in user, count == 3)
            self.assertEqual("Indented paths" in system, count == 3)
            self.assertEqual("## Hint" in user, count == 3)
            self.assertEqual("Knowledge Name|Description|Definition" in user, count == 3)

    def test_qualified_json_names_in_both_stages(self):
        from hybridlink.table_selection.prompt_v3 import SchemaPrompt

        name = "ANALYTICS.RAW.EVENTS"
        schema = SchemaPrompt(dict(table_names=[name], column_names=[[0, "payload"]],
            column_types=["json"], column_descriptions=[dict(column_meaning="Event",
            fields_meaning={"payment": {"status": "Payment outcome"}})]))
        for level, columns in (("table", None), ("column", [(name, "payload")])):
            names, messages = schema.prepare(level, "Find failed payments.", [name], columns=columns)
            system, user = [m["content"] for m in messages]
            self.assertNotIn("Declared foreign keys", system)
            self.assertIn("Indented paths", system)
            self.assertIn("payload.payment.status", user)
            if level == "table":
                self.assertEqual(names, [name])
                self.assertIn("containing table", system)
                self.assertIn("exact spelling and capitalization of each table name", user)
                self.assertIn(name, user)
            else:
                self.assertEqual(names, [name + ".payload", name + ".*"])
                self.assertIn("entire parent JSON column", system)
                self.assertIn("Do not include duplicate entries or nested field paths.", user)

    def test_bridge_and_key_completion_with_a_pruned_table(self):
        from hybridlink.table_selection.prompt_v3 import SchemaPrompt

        schema = SchemaPrompt(dict(table_names=["Stores", "Sales", "Audit"],
            column_names=[[0, "id"], [1, "id"], [1, "store_id"], [1, "amount"],
                          [2, "store_id"], [2, "sale_id"], [2, "comment"]],
            primary_keys=[0, 1], foreign_keys=[[2, 0], [4, 0], [5, 1]]))
        tables = h.complete_tables(list(schema.tables), ["Stores", "Sales"], schema.edges)
        self.assertEqual(tables, ["Stores", "Sales", "Audit"])
        pool = list(schema.columns)
        vocabulary, prompt = schema.prepare("column", "Total sales per store", tables, columns=pool)
        self.assertIn("Review removal decisions.", prompt[0]["content"])
        self.assertIn("Declared foreign keys", prompt[0]["content"])
        # Exercise both explicit selection and automatic bridge insertion.
        with ThreadPoolExecutor(max_workers=1) as owner:
            engine = SimpleNamespace(name="BIRD", owner=owner,
                prepare_table=lambda *args: (None, tables, [], schema.edges),
                prepare_column=lambda *args: (pool, vocabulary, prompt, {("Stores", "id"), ("Sales", "id")}))
            for selected in (["Stores", "Sales"], tables):
                for removals in (["Audit.*"], ["Audit.store_id", "Audit.sale_id", "Audit.comment"]):
                    with self.subTest(selected=selected, removals=removals):
                        def answer(stage, prompt, names, *, attempt):
                            return json.dumps(selected if stage == "table" else removals + ["Sales.id"])
                        result = h.Engine.predict(engine, dict(question="Total sales per store",
                            external_knowledge=None), SimpleNamespace(select=answer), db="shop")
                        trace = result["stage_outputs"]
                        self.assertEqual(trace["completed_tables"], ["Stores", "Sales", "Audit"])
                        self.assertFalse(any(t == "Audit" for t, _ in trace["kept_columns"]))
                        self.assertEqual(trace["retained_tables"], ["Stores", "Sales", "Audit"])
                        final = result["schema_linking"]["final"]
                        self.assertEqual([t["table"] for t in final["tables"]], trace["retained_tables"])
                        self.assertEqual({(c["table"], c["column"]) for c in final["columns"]},
                                         {("Stores", "id"), ("Sales", "id"), ("Sales", "store_id"),
                                          ("Sales", "amount"), ("Audit", "store_id"), ("Audit", "sale_id")})

    def test_drop_only_tables_empty_after_key_completion(self):
        tables = ["D.S.A", "D.S.Audit", "Unrelated", "Unseen"]
        pool = [("D.S.A", "id"), ("D.S.Audit", "id"), ("D.S.Audit", "note"), ("Unrelated", "id")]
        kept = set(pool) - h.selected_columns(pool, ["D.S.A.*", "D.S.Audit.id", "Unrelated.*"])
        edges = [(pool[1], pool[0]), (pool[1], ("Outside", "id"))]
        final = h.complete(kept, tables, {pool[0], pool[3]}, edges)
        self.assertEqual(final, set(pool[:3]))
        self.assertEqual(h.tables_after_completion(tables, final), ["D.S.A", "D.S.Audit"])
        empty = h.complete(set(), tables, set(pool), edges)
        self.assertEqual(empty, set())
        self.assertEqual(h.tables_after_completion(tables, empty), [])

    def test_retained_bridge_can_still_recover_join_keys(self):
        pool = [("A", "id"), ("B", "id"), ("Link", "a"), ("Link", "b")]
        edges = [(pool[2], pool[0]), (pool[3], pool[1])]
        tables = h.complete_tables(["A", "B", "Link"], ["A", "B"], edges)
        kept = set(pool) - h.selected_columns(pool, ["Link.b"])
        final = h.complete(kept, tables, set(), edges)
        self.assertEqual(final, set(pool))
        self.assertEqual(h.tables_after_completion(tables, final), ["A", "B", "Link"])

    def test_empty_tables_do_not_reach_sql_generation(self):
        pool = [("A", "id"), ("B", "id")]
        with ThreadPoolExecutor(max_workers=1) as owner:
            engine = SimpleNamespace(name="BIRD", owner=owner,
                prepare_table=lambda *args: (None, ["A", "B"], [], []),
                prepare_column=lambda *args: (pool, ["A.id", "A.*", "B.id", "B.*"], [], set(pool)))
            for removed, expected in [(["B.*"], ["A"]), (["A.id", "B.*"], [])]:
                with self.subTest(removed=removed):
                    def answer(stage, prompt, names, *, attempt):
                        return json.dumps(["A", "B"] if stage == "table" else removed)
                    result = h.Engine.predict(engine, dict(question="Count rows", external_knowledge=None),
                                              SimpleNamespace(select=answer), db="test")
                    self.assertEqual(result["stage_outputs"]["completed_tables"], ["A", "B"])
                    self.assertEqual(result["stage_outputs"]["retained_tables"], expected)
                    final = result["schema_linking"]["final"]
                    self.assertEqual([t["table"] for t in final["tables"]], expected)
                    self.assertEqual([c["table"] for c in final["columns"]], expected)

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
