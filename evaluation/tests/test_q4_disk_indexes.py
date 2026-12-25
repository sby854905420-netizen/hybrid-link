from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
from tool import disk_indexes as disk
from tool.agent_retrieval import MappedFlatL2, persistent_agents, top_k
from tool.recover_generation import clean_explorer
from evaluation.tests.test_q4_agents import bundle, catalog
from tool.prompt_text import verify_prompt


class DiskIndexTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        dep = patch.object(disk, "version", return_value="test")
        dep.start()
        self.addCleanup(dep.stop)
        self.rows = ["zero", "one", "零", "zero"]
        self.encoder = Mock(side_effect=lambda docs: np.asarray([[len(d)] * disk.DIM for d in docs], np.float32))

    def build(self):
        return disk.matrix(self.root, "BIRD", "link", self.rows, self.encoder)

    def test_concurrent_reload_change_and_corruption(self):
        with ThreadPoolExecutor(2) as pool:
            a, b = list(pool.map(lambda _: self.build(), range(2)))
        self.assertFalse(a.flags.writeable)
        self.assertIsInstance(a,np.memmap)
        self.assertEqual(self.encoder.call_count,1)
        np.testing.assert_array_equal(a,b)
        self.rows.reverse()
        c = self.build()
        self.assertNotEqual(a.filename,c.filename)
        self.assertEqual(self.encoder.call_count,2)
        with open(c.filename,"r+b") as stream:
            stream.seek(-1,2)
            stream.write(b"9")
        self.assertTrue(np.isfinite(self.build()).all())
        self.assertEqual(self.encoder.call_count,3)

    def test_reject_invalid(self):
        for result in (np.ones((4,2)),np.full((4,disk.DIM),np.nan)):
            with self.assertRaises(ValueError):
                disk.matrix(self.root,"BIRD","link",self.rows,lambda _:result)
        self.assertFalse(list(self.root.rglob("ready.json")))

    @skipUnless(find_spec("faiss"),"FAISS not installed")
    def test_autolink_order_including_ties_and_warm_reload(self):
        import faiss
        import baseline.autolink.q4_agents as agents
        data = bundle(catalog("alpha",150))
        data.name = "BIRD"
        original = agents.build
        rng = np.random.default_rng(10)
        x = rng.normal(size=(150,disk.DIM)).astype('float32')
        x[4:18] = x[0]
        ref = faiss.IndexFlatL2(disk.DIM)
        ref.add(x)
        for first in (True,False):
            def encode(docs):
                if not docs:
                    return []
                if not first:
                    self.fail("warm cache re-encoded corpus")
                return x
            with persistent_agents(self.root, "BIRD", "autolink"):
                engine=agents.build("autolink",data,encode,explorer=self.fail)
                idx=engine.agent.index
                self.assertIsInstance(idx, MappedFlatL2)
                for q in x[:4]:
                    for a,b in zip(ref.search(q[None],150),idx.search(q[None],150)):
                        np.testing.assert_array_equal(a,b)
            self.assertIs(agents.build,original)

    @skipUnless(find_spec("llama_index"),"Pinned LlamaIndex not installed")
    def test_linkalign_mask_and_heap_tie_breaks(self):
        from llama_index.core.indices.query.embedding_utils import get_top_k_embeddings
        x = self.build()
        for ids in ([0,3,2,1],[2,1],[3,0]):
            q = np.asarray(x[0])
            old = get_top_k_embeddings(q,x[ids],embedding_ids=ids,similarity_top_k=2)
            self.assertEqual(list(zip(*old)),top_k(q,x,ids,2))

    def test_json_result_is_lossless(self):
        raw = json.dumps({"rows":[["中\ufffd文",r"\ufffd"]]}, ensure_ascii=False)
        tool=Mock(return_value=raw)
        with clean_explorer(lambda _:nullcontext(tool),None) as call:
            safe=call("SELECT id FROM x")
        verify_prompt(safe)
        self.assertEqual(json.loads(raw),json.loads(safe))
        tool.assert_called_once_with("SELECT id FROM x")
