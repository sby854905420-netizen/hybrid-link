import unittest
from evaluation.interventions import column_variants, table_targets


class Interventions(unittest.TestCase):
    def test_matched_k_and_bridge(self):
        edges = [(('A','id'),('B','a')), (('C','id'),('B','c'))]
        trace = dict(table_candidates=['A','B','C'], selected_tables=['A','C'], completed_tables=['A','B','C'])
        self.assertEqual(table_targets(trace, edges), {'T2':['A','B'], 'T3':['A','C']})

    def test_drop_empty_after_each_intervention(self):
        edges = [(('A','key'),('B','id'))]
        trace = dict(completed_tables=['A','B','C'], column_candidates=[('A','key'),('B','id'),('C','name')],
                     kept_columns=[('A','key')])
        tables = {v:t for v,t,_ in column_variants(trace,set(),edges)}
        self.assertEqual(tables, dict(Full=['A','B'],C1=['A','B','C'],C2=['A'],C3=['A','B','C']))
