import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch

from hybridlink import engine as h
from hybridlink import router
from hybridlink.samples import project


class TopFive(unittest.TestCase):
    def setUp(self):
        self.db = dict(db_id='warehouse',table_names=['Customers','Orders'],
                       column_names=[[0,'id'],[1,'id'],[1,'customer_id']],column_types=['int']*3,
                       primary_keys=[],foreign_keys=[])

    def test_potential_visible_only(self):
        view = h.CatalogViews([self.db],None)
        self.assertEqual(view.search[0]['foreign_keys'],[[2,0]])
        self.assertEqual(view.layouts['warehouse'].edges,[])
        self.assertFalse(self.db['foreign_keys'])
        for level,cols in [('table',None),('column',[('Customers','id'),('Orders','customer_id')])]:
            _,msg = view.prepare('warehouse',level,'count orders',self.db['table_names'],columns=cols)
            self.assertIn('## Potential Join Relationships',msg[-1]['content'])
            self.assertNotIn('## Foreign Keys',msg[-1]['content'])
            self.assertNotIn('\nPK id',msg[-1]['content'])
        _,msg = view.prepare('warehouse','column','count',self.db['table_names'],columns=[('Customers','id')])
        self.assertNotIn('## Potential Join Relationships',msg[-1]['content'])

    def test_no_inference_on_partial_declarations(self):
        declared = dict(self.db,db_id='d',primary_keys=[0],foreign_keys=[[2,0]])
        with patch('hybridlink.schema.infer',side_effect=AssertionError):
            view = h.CatalogViews([self.db,declared],None)
        _,msg = view.prepare('d','table','x',declared['table_names'])
        self.assertIn('## Foreign Keys',msg[-1]['content'])
        self.assertIn('\nPK id',msg[-1]['content'])
        self.assertFalse(view.inferred)

    def test_clean(self):
        db = dict(sample_rows={'T':[dict(a='a'*64,b='b'*65,c='a\ufffd',d=0,e=b'bytes')]})
        display,_ = project(db,list)
        self.assertEqual(display['sample_rows']['T'][0],dict(a='a'*64,b=None,c=None,d=0,e=None))
        self.assertTrue(db['sample_rows']['T'][0]['b'])

    def test_fusion_uses_fifth_option_and_preserves_ranking_order_on_ties(self):
        choices = list("edcba")
        row = dict(options=choices, candidates=[dict(db=k,channels=[.5]*3) for k in "cdbea"])
        self.assertEqual(router.fuse(row,[0,0,0,0,8]),"a")
        self.assertEqual(router.fuse(row,[0,0,0,0,0]),"c")
        with self.assertRaises(ValueError):
            router.fuse(row,[0]*3)

    def test_dense_rank_includes_knowledge_without_a_fourth_channel(self):
        names = "fedcba"
        dbs = [dict(self.db, db_id=name) for name in names]
        knowledge = {"f": [dict(knowledge="Revenue", description="Sales", definition="sum")]}
        docs, lines = router.catalog_documents(dbs, knowledge)
        self.assertEqual(set(docs), {"column", "table", "database", "rule"})
        vectors = {view: np.tile([0., 1.], (len(entries), 1)) for view, entries in docs.items()}
        vectors["rule"][0] = [1., 0.]
        vectors["column"][3] = [1., 0.]
        vectors["table"][4] = [1., 0.]
        with patch("sqlite3.connect", side_effect=AssertionError("Unexpected sparse index")):
            index = router.CatalogIndex(docs, vectors, rule_lines=lines)
            q = dict(id="q", question="Revenue", external_knowledge="Sales in Q1")
            row = router.prepare(index, q, np.array([1., 0.]))
        self.assertEqual([c["db"] for c in row["candidates"]], list("defab"))
        self.assertEqual([c["channels"] for c in row["candidates"][:3]],
                         [[0, 1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertIn("Revenue | Sales | sum", row["prompt"])
        self.assertIn("Evidence: Sales in Q1", row["prompt"])

    def test_fusion_uses_three_channel_mean_and_rejects_archived_rows(self):
        row = dict(options=list("abcde"),
                   candidates=[dict(db=k, channels=[1., 0., 0.] if k == "a" else [0.]*3)
                               for k in "abcde"])
        # LLM probabilities are 0.15 and 0.45. A retrieval margin of 1/3 beats 0.30.
        logits = np.log([.15, .45, .15, .15, .10])
        self.assertEqual(router.fuse(row, logits), "a")
        for c in row["candidates"]:
            c["channels"].insert(0, 0.)
        with self.assertRaises(ValueError):
            router.fuse(row, logits)
        from evaluation import archive
        self.assertEqual(archive.fuse(row, logits), "b")
