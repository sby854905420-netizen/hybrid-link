"""Regression cases covering the distinction between table and column metrics."""
from pathlib import Path
from unittest import TestCase

from evaluation.__main__ import schedule
from evaluation.evaluate_metrics import evaluate_payload
from evaluation.linking import split_usage
from tool.protocol import directory, SEEDS


class Metrics(TestCase):
    def score(self, *, db="d", tables=("a", "b"), cols=(), method="hybrid_link", failed=False):
        gold = dict(id="q",db_id="d",tables=["a","b"],columns_by_table={"a":["x","y"]})
        columns = [dict(db_id=db,table="a",column=c) for c in cols]
        final = dict(tables=[dict(db_id=db,table=t) for t in tables] if not failed else [],
                     columns=columns)
        row = dict(id="q",database_selection=dict(selected_db_ids=[db]),usage=None,
                   schema_linking=dict(final=final), stage_outputs=dict(completed_tables=tables))
        data = dict(dataset="BIRD",method=method,predictions=[row],
                    model_names=dict(database_selection="test",schema_linking="test"))
        return evaluate_payload(data,[gold],Path("test"),catalog={("d","a"):{"x","y"}})

    def test_column_failure_preserves_table_stage(self):
        s = self.score(failed=True)
        self.assertEqual([s[k] for k in ("LA","FR-T","P-T","FR-C","P-C","R-C")], [1,1,1,0,0,0])
        self.assertIsNone(s["Avg_LLM_Calls"])
        self.assertIsNone(s["Avg_time"])

    def test_missing_table_dependency(self):
        s = self.score(tables=["a"],cols=["*"])
        self.assertEqual([s[k] for k in ("FR-T","P-T","FR-C","P-C","R-C")],[0,1,0,1,1])

    def test_extra_predictions_duplicates_and_partial_recall(self):
        s = self.score(tables=["a","b","c"],cols=["x","x","y","z"])
        self.assertEqual([s[k] for k in ("FR-T","P-T","FR-C","P-C","R-C")],[1,2/3,1,2/3,1])
        s = self.score(cols=["x"])
        self.assertEqual((s["R-C"],s["P-C"]),(.5,1))

    def test_wrong_database_and_undefined_la(self):
        s = self.score(db="other",cols=["x","y"])
        self.assertEqual([s[k] for k in ("LA","FR-T","P-T","FR-C","P-C","R-C")],[0]*6)
        self.assertIsNone(self.score(method="autolink")["LA"])

    def test_usage(self):
        record = dict(usage=dict(linking_total=dict(total_tokens=10)),
                      stage_outputs=dict(database_selection=[dict(input_tokens=3,output_tokens=1)],
                                         schema_linking=[dict(input_tokens=4,output_tokens=2)]))
        self.assertEqual(split_usage(record,2),(7,3))
        with self.assertRaises(ValueError):
            split_usage(record,1)
        with self.assertRaises(ValueError):
            split_usage(record,0)

    def test_manifest_layout(self):
        items = list(schedule())
        self.assertEqual(len(items),177)
        self.assertEqual(len({directory(*r) for r in items}),165)
        for args in [('Spider2','autolink',SEEDS[0]),('BIRD','bm25',SEEDS[0]),
                     ('MMQA','link',None),('MMQA','link',SEEDS[0],'T1')]:
            with self.assertRaises(ValueError):
                directory(*args)
