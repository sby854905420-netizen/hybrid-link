"""Tiny local fixtures only. No production cache, model, GPU or network."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tool import baseline_runtime as runtime
from baseline.bm25.adapter import BM25
from baseline.embedding.adapter import Embedding
from tool import static_indexes as cache


class Encoder:
    # Ensure weighted chunks include a split.
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: range(3100))

    def __init__(self):
        self.counts = []

    def encode(self, texts, convert_to_list=False):
        self.counts.append(len(texts))
        matrix = np.empty((len(texts), cache.DIM), dtype=np.float32)
        for row, text in zip(matrix, texts):
            row[:] = np.random.default_rng(int.from_bytes(sha256(text.encode()).digest()[:8], "big")).normal(size=cache.DIM)
            row /= np.linalg.norm(row)
        return matrix


class StaticIndexes(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dbs = [dict(db_id=name, table_names=[table],
                         column_names=[[-1, "*"], [0, "age"], [0, "code"], [0, "description"]],
                         column_descriptions=["", name, "", "status"])
                    for name, table in (("a", "Students"), ("b", "Players"))]
        self.bundle = SimpleNamespace(name="BIRD", databases=self.dbs)
        self.encoder = Encoder()
        self.runtime = SimpleNamespace(embedder=lambda name: self.encoder)
        self.enterContext(patch.object(cache,"dataset_root",side_effect=lambda name:self.root/name))
        data = self.root / "BIRD/paper"
        cache.atomic_write_json(data / "db_info.json", self.dbs)
        cache.atomic_write_json(data / "manifest.json",
                                dict(dataset="BIRD", inputs={"db_info": cache.sha256(data / "db_info.json")}))
        cache.atomic_write_json(self.root / "BIRD/embedding/single_run/run.json",
                                dict(dataset="BIRD", method="embedding", k=20, embedding=cache.MODEL,
                                     embedding_revision=cache.REV, embedding_encoding=cache.QWEN_EMBEDDING_ENCODING,
                                     vllm="test"))
        self.enterContext(patch("importlib.metadata.version", return_value="test"))
        self.enterContext(patch.object(cache, "_tokenizer", return_value=self.encoder.tokenizer))

    def args(self, method):
        return SimpleNamespace(method=method, k=20, vector_root=self.root / "indexes/retrieval/BIRD" / method)

    def test_fts_exact_read_only_reload(self):
        args = self.args("bm25")
        before = runtime.create
        with closing(BM25(self.dbs, 20)) as expected, cache.persistent(self.root, "BIRD", "bm25"):
            with runtime.create(args, self.bundle, self.runtime) as actual:
                for text in ("age", "players code", "noHits", "and with"):
                    self.assertEqual(expected.predict(text, "status"), actual.predict(text, "status"))
                    self.assertEqual(expected.trace, actual.trace)
                with self.assertRaises(sqlite3.OperationalError):
                    actual.conn.execute("DELETE FROM db")
        self.assertIs(before, runtime.create)
        files = cache.prepare(self.root, "BIRD", "bm25")
        self.assertEqual([p.suffix for p in files], [".sqlite3", ".json"])
        with patch.object(BM25, "_build", side_effect=AssertionError):
            self.assertEqual(cache.prepare(self.root, "BIRD", "bm25"), files)
        files[0].write_bytes(b"broken")
        with self.assertRaises(ValueError):
            cache.prepare(self.root, "BIRD", "bm25")

    def test_cold_original_and_warm_read_only_map(self):
        args = self.args("embedding")
        with self.assertRaises(FileNotFoundError):
            cache.prepare(self.root, "BIRD", "embedding")
        self.assertEqual(self.encoder.counts, [])
        for stale in ('columns-other.npz', 'db-chunks-other.npz', 'layout-other.json'):
            (args.vector_root/stale).write_bytes(b'old')
        wanted = Embedding(self.dbs, 20, encode=Encoder().encode, tokenizer=self.encoder.tokenizer)
        with cache.persistent(self.root, "BIRD", "embedding"):
            with runtime.create(args, self.bundle, self.runtime) as engine:
                self.assertEqual(self.encoder.counts, [4, 6])
                np.testing.assert_array_equal(engine.db_vectors, wanted.db_vectors)
                np.testing.assert_array_equal(engine.vectors, wanted.vectors)
        paths = cache.prepare(self.root, "BIRD", "embedding")
        self.assertEqual([p.suffix for p in paths], [".npz", ".npz", ".json"])
        before = {p: p.stat().st_mtime_ns for p in paths}
        with patch.object(cache, "_tokenizer", side_effect=AssertionError), \
             patch.object(np, "load", side_effect=AssertionError), cache.persistent(self.root, "BIRD", "embedding"):
            with runtime.create(args, self.bundle, self.runtime) as engine:
                self.assertIsInstance(engine.vectors, np.memmap)
                self.assertFalse(engine.vectors.flags.writeable)
                self.assertEqual(engine.predict("age", "players"), wanted.predict("age", "players"))
                self.assertEqual(engine.trace, wanted.trace)
                self.assertEqual(self.encoder.counts, [4, 6, 1])
            self.assertEqual(paths, cache.prepare(self.root, "BIRD", "embedding"))
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in paths})
        paths[1].write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            cache.prepare(self.root, "BIRD", "embedding")

    def test_concurrent_build_and_context_teardown(self):
        original = runtime.create

        def query(i):
            with cache.persistent(self.root, "BIRD", "bm25"):
                with runtime.create(self.args("bm25"), self.bundle, self.runtime) as engine:
                    result = engine.predict("age", "")
            return result, cache.prepare(self.root, "BIRD", "bm25")

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(query, range(10)))
        self.assertTrue(all(r == results[0] for r in results))
        self.assertIs(original, runtime.create)
        with self.assertRaises(ValueError), cache.persistent(self.root, "BIRD", "bm25"):
            with runtime.create(self.args("embedding"), self.bundle, self.runtime):
                self.fail()
        self.assertIs(original, runtime.create)

    def test_catalog_mismatch_does_not_rebuild(self):
        schema = self.root / "BIRD/paper/db_info.json"
        schema.write_text("[]")
        with self.assertRaisesRegex(ValueError, "Stale"):
            cache.prepare(self.root, "BIRD", "bm25")

    def test_map_rejects_bad_layout_and_nonfinite_data(self):
        path = self.root / "fake.npz"
        for matrix in [np.ones((2, 8), dtype=np.float32), np.ones((2, cache.DIM), dtype=np.float64),
                       np.full((2, cache.DIM), np.nan, dtype=np.float32)]:
            np.savez(path, matrix=matrix)
            with self.assertRaises(ValueError):
                cache._map(path, 2, validate=True)
        np.savez_compressed(path, matrix=matrix)
        with self.assertRaises(ValueError):
            cache._map(path, 2, validate=True)
