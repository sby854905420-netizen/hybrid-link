import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from baseline import sxfmr
from baseline.sxfmr.runner import table_index


class TestSXFMR(unittest.TestCase):
    def test_mean_routing_and_physical_names(self):
        groups = {("a", "b.T"): ["UserID"], ("a", "Rare_Table"): ["col"], ("a.b", "T"): ["UserID"]}
        self.assertEqual(sxfmr.documents(groups), ["a b.t user id", "a rare table col", "a.b t user id"])
        encode = Mock(return_value=[[1, 0]])
        agent = sxfmr.SXFMR(groups, encode, sxfmr.unit([[1, 0], [0, 1], [3, 4]]))
        result = agent.predict("test", "hint")
        encode.assert_called_once_with(["test"])
        self.assertEqual(result["database_selection"]["selected_db_ids"], ["a.b"])
        self.assertEqual(result["schema_linking"]["final"]["columns"],
                         [dict(db_id="a.b", table="T", column="UserID")])

    def test_global_table_cutoff_before_aggregation(self):
        groups = {("z", "first"): [f"id{i}" for i in range(27)], ("z", "last"): ["not_selected"]}
        groups.update({("a", str(i)): ["id"] for i in range(20)})
        matrix = sxfmr.unit([[1, 0], [-1, 0]] + [[4, 3]] * 20)
        agent = sxfmr.SXFMR(groups, lambda _: [[1, 0]], matrix)
        final = agent.predict("q", "")["schema_linking"]["final"]
        self.assertEqual(len(agent.trace["retrieved"]), 20)
        self.assertEqual(final["tables"], [dict(db_id="z", table="first")])
        self.assertEqual(len(final["columns"]), 27)

    def test_stable_tie_and_star(self):
        groups = sxfmr.catalog([dict(db_id=d, table_names=["T"], column_names=[[-1, "*"], [0, "ID"]])
                                for d in ["z", "a"]])
        agent = sxfmr.SXFMR(groups, lambda _: [[1]], np.ones((2, 1)))
        self.assertEqual(agent.predict("q", "")["schema_linking"]["final"]["columns"],
                         [dict(db_id="z", table="T", column="ID")])

    def test_persistent_index_validation(self):
        with TemporaryDirectory() as tmp:
            encode = Mock(return_value=np.ones((1, 768)))
            args = (Path(tmp), "BIRD", {("a", "T"): ["c"]}, encode, {})
            first, key = table_index(*args)
            second, again = table_index(*args)
            self.assertEqual(key, again)
            self.assertFalse(second.flags.writeable)
            encode.assert_called_once()
            with open(first.filename, "ab") as stream:
                stream.write(b"unexpected")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                table_index(*args)
