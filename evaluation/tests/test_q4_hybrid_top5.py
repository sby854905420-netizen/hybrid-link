import unittest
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
        row = dict(options=choices, candidates=[dict(db=k,channels=[.5]*4) for k in "cdbea"])
        self.assertEqual(router.fuse(row,[0,0,0,0,8]),"a")
        self.assertEqual(router.fuse(row,[0,0,0,0,0]),"c")
        with self.assertRaises(ValueError):
            router.fuse(row,[0]*3)
