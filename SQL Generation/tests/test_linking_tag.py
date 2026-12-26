from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]
from avsql.inputs import predictions
from tool.protocol import directory, SEEDS
from tool.json_utils import atomic_write_json
from tool.provenance import sha256


class TaggedInputs(unittest.TestCase):
    def test_only_current_sealed_predictions(self):
        bundle = SimpleNamespace(name='BIRD',questions=[dict(question='Count?',id='one',external_knowledge=None)])
        seed = SEEDS[0]
        with TemporaryDirectory() as td, patch('avsql.inputs.ROOT', Path(td)):
            base = directory('BIRD','hybrid_link',seed,root=Path(td)/'experiments'/'study')
            base.mkdir(parents=True)
            source = base/'prediction.json'
            atomic_write_json(source,dict(dataset='BIRD',method='hybrid_link',predictions=bundle.questions))
            atomic_write_json(base/'sealed.json',dict(count=1,sha256=sha256(source)))
            def read():
                return list(predictions(bundle,'hybrid_link',seed,linking_tag='study'))
            for k in (5,9):
                atomic_write_json(base/'run.json',dict(selector_source='dense_top5_low',seed=seed,
                    table_top_k_per_channel=k,column_top_k_per_table_per_channel=30,selection_prompt_version='v1'))
                if k==5:
                    self.assertRaises(ValueError,read)
                else:
                    self.assertEqual(read(),bundle.questions)
            source.write_text('{}')
            self.assertRaises(ValueError,read)
