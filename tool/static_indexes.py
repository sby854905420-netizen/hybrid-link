"""Disk-backed Q4 retrieval. Offline prepare never loads a model or encodes text."""
from contextlib import closing, contextmanager
from contextvars import ContextVar
import fcntl
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from threading import Lock
import zipfile

import numpy as np

from tool import baseline_runtime as adapters
from baseline.bm25.adapter import BM25
from tool.catalog import physical
from baseline.embedding.adapter import Embedding, chunks, document
from tool.retrieval import fields
from config import EMBEDDING_MODEL_NAME as MODEL, dataset_root, MODEL_REVISIONS, QWEN_EMBEDDING_ENCODING
from tool.json_utils import atomic_write_json, load_json
from tool.provenance import sha256

REV = MODEL_REVISIONS[MODEL]
DB_FIELDS = ("db_id", "table_names", "column_names", "column_descriptions", "value_descriptions")
DIM = 1024


def _directory(root, dataset, method):
    if dataset not in ("BIRD", "MMQA", "Spider2", "LiveSQLBench") or method not in ("bm25", "embedding"):
        raise ValueError("Expected a Q4 dataset and retrieval method")
    return Path(root) / "indexes" / "retrieval" / dataset / method


@contextmanager
def _locked(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(folder, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            # A cold encoder can fork a long-lived worker inheriting this fd.
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _catalog(root, dataset):
    path = dataset_root(dataset) / "paper"
    if not (path / "manifest.json").exists():
        from tool.cohort import cohort
        return cohort(dataset).databases
    meta = load_json(path / "manifest.json")
    schema = path / "db_info.json"
    if meta["dataset"] != dataset or sha256(schema) != meta["inputs"]["db_info"]:
        raise ValueError("Stale Q4 catalog")
    return load_json(schema)


def _signature(dbs, dataset, method):
    digest = hashlib.sha256(f"q4-static-v1:{dataset}:{method}".encode())
    names = set()
    for db in dbs:
        if db["db_id"] in names:
            raise ValueError("Duplicate database")
        names.add(db["db_id"])
        payload = [db.get(k) for k in DB_FIELDS]
        digest.update(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode())
    if not names:
        raise ValueError("Empty Q4 catalog")
    return digest.hexdigest()


def _connect(path):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA cache_size=-4096")
    return conn


def _fts(folder, dbs, key):
    path = folder / f"fts-{key}.sqlite3"
    if path.is_symlink():
        raise ValueError("Unexpected FTS5 symlink")
    if not path.exists():
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        os.close(fd)
        try:
            with closing(sqlite3.connect(tmp)) as conn:
                conn.execute("PRAGMA cache_size=-4096")
                conn.execute("PRAGMA temp_store=FILE")
                engine = BM25.__new__(BM25)
                engine.conn = conn
                engine._build(dbs)  # original FTS5 fields, tokenizer and insertion order
                conn.execute("CREATE TABLE source (fingerprint TEXT)")
                conn.execute("INSERT INTO source VALUES (?)", (key,))
                conn.commit()
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    with closing(_connect(path)) as conn:
        if (conn.execute("SELECT fingerprint FROM source").fetchall() != [(key,)]
                or conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]
                or conn.execute("SELECT count(*) FROM db").fetchone()[0] != len(dbs)):
            raise ValueError("Invalid FTS5 index")
        for i, db in enumerate(dbs):
            if conn.execute(f"SELECT count(*) FROM cols{i}").fetchone()[0] != sum(1 for _ in physical(db)):
                raise ValueError("Wrong FTS5 column count")
    return path


def _map(path, rows, *, validate=False):
    """np.savez emits one stored NPY member. Its data offset includes the local ZIP64 extras."""
    with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        member, = archive.infolist()
        if member.filename != "matrix.npy" or member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1:
            raise ValueError("Expected one uncompressed matrix.npy")
        with archive.open(member) as data:
            start = stream.tell()
            if np.lib.format.read_magic(data) != (1, 0):
                raise ValueError("Unsupported vector format")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(data)
            offset = start + data.tell()
            if (shape != (rows, DIM) or fortran or dtype != np.float32
                    or member.file_size != data.tell() + rows * DIM * dtype.itemsize):
                raise ValueError("Vector dimensions or dtype changed")
            if validate:
                # Read through ZipExtFile for CRC verification, bounded to 1 MiB.
                while block := data.read(1 << 20):
                    matrix = np.frombuffer(block, dtype=dtype).reshape(-1, DIM)
                    if not np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-4):
                        raise ValueError("Non-normalized or non-finite vectors")
        return np.memmap(stream, dtype=dtype, mode="r", offset=offset, shape=shape)


def _tokenizer():
    from tokenizers import Tokenizer
    from tool.models import embedding
    path = embedding(MODEL)
    return Tokenizer.from_file(str(path / "tokenizer.json"))


def _embedding_files(folder, dbs, version):
    # Match the original VectorCache keys without materializing all documents at once.
    digest = hashlib.sha256(f"vllm-{version}:native-pooling:v2:{REV}".encode())
    digest.update(QWEN_EMBEDDING_ENCODING.encode())
    col_hash, db_hash = digest.copy(), digest.copy()

    def add(key, text):
        raw = text.encode("utf8")
        key.update(len(raw).to_bytes(8, "big"))
        key.update(raw)

    tokenizer = _tokenizer()
    weights = []
    for db in dbs:
        docs = [document(fields(db, *row)) for row in physical(db)]
        for doc in docs:
            add(col_hash, doc)
        weights.append([])
        for text, weight in chunks(docs, tokenizer):
            add(db_hash, text)
            weights[-1].append(weight)
    return [folder / f"db-chunks-{db_hash.hexdigest()}.npz", folder / f"columns-{col_hash.hexdigest()}.npz"], weights


def _prepare(root, dataset, method, dbs, build=None):
    folder = _directory(root, dataset, method)
    key = _signature(dbs, dataset, method)
    if method == "embedding":
        meta = load_json(root / dataset / method / "single_run/run.json")
        if (meta["dataset"], meta["method"], meta["k"], meta["embedding"], meta["embedding_revision"],
            meta["embedding_encoding"]) != (dataset, method, 20, MODEL, REV, QWEN_EMBEDDING_ENCODING):
            raise ValueError("Unexpected embedding configuration")
        key = hashlib.sha256((key + REV + QWEN_EMBEDDING_ENCODING + meta["vllm"]).encode()).hexdigest()
    layout = folder / f"layout-{key}.json"
    if layout.exists():
        info = load_json(layout)
        paths = [folder / name for name in info["files"]]
        if (info["key"] != key or any(p.parent != folder or p.is_symlink() or
                                       sha256(p) != info["files"][p.name] for p in paths)):
            raise ValueError("Static index checksum mismatch")
        weights = info["weights"]
    else:
        if method == "bm25":
            paths, weights = [_fts(folder, dbs, key)], []
        else:
            paths, weights = _embedding_files(folder, dbs, meta["vllm"])
            if build and any(not p.is_file() for p in paths):
                build()
            if any(not p.is_file() or p.is_symlink() for p in paths):
                raise FileNotFoundError("Missing original Q4 vectors for this catalog")
            _map(paths[0], sum(map(len, weights)), validate=True)
            _map(paths[1], sum(map(sum, weights)), validate=True)
        atomic_write_json(layout, dict(key=key, files={p.name: sha256(p) for p in paths}, weights=weights))
    if method == "embedding":
        if (len(paths) != 2 or not paths[0].name.startswith("db-chunks-") or not paths[1].name.startswith("columns-")
                or len(weights) != len(dbs) or any(not w or any(type(x) is not int or x <= 0 for x in w)
                    or sum(w) != sum(1 for _ in physical(db)) for db, w in zip(dbs, weights))):
            raise ValueError("Invalid vector layout")
    elif paths != [folder / f"fts-{key}.sqlite3"]:
        raise ValueError("Invalid FTS5 layout")
    return [*paths, layout], weights


def prepare(root, dataset, method, dbs=None):
    """Publish only new caches; existing vectors, predictions and run metadata are read-only."""
    root = Path(root)
    with _locked(_directory(root, dataset, method)):
        return _prepare(root, dataset, method, dbs if dbs is not None else _catalog(root, dataset))[0]


class _DiskBM25(BM25):
    def __init__(self, dbs, path):
        self.k = 20
        self.tables = {db["db_id"]: f"cols{i}" for i, db in enumerate(dbs)}
        self.names = list(self.tables)
        self.columns = {db["db_id"]: [(t, c) for _, t, c in physical(db)] for db in dbs}
        self.conn = _connect(path)


class _MappedEmbedding(Embedding):
    def __init__(self, dbs, paths, weights, embedder):
        self.k = 20
        self.encode = lambda texts: np.asarray(embedder.encode(texts, convert_to_list=False), dtype=np.float32)
        self.names = [db["db_id"] for db in dbs]
        self.columns, self.slices = {}, {}
        blocks = _map(paths[0], sum(map(len, weights)))
        means = []
        start = offset = 0
        for db, weights_for_db in zip(dbs, weights, strict=True):
            name = db["db_id"]
            self.columns[name] = [(t, c) for _, t, c in physical(db)]
            self.slices[name] = slice(start, start + len(self.columns[name]))
            start = self.slices[name].stop
            end = offset + len(weights_for_db)
            mean = np.average(blocks[offset:end], weights=weights_for_db, axis=0)
            norm = np.linalg.norm(mean)
            if not np.isfinite(norm) or not norm:
                raise ValueError("Invalid database vector")
            means.append(mean / norm)
            offset = end
        from tool.dense import index
        self.db_vectors = index(np.asarray(means, dtype=np.float32))
        self.vectors = index(_map(paths[1], start))


@contextmanager
def _cached(original, target, args, bundle, runtime):
    root, dataset, method = target
    if args.method != method or bundle.name != dataset or args.k != 20:
        raise ValueError("Unexpected Q4 retrieval configuration")
    folder = _directory(root, dataset, method)
    dbs = bundle.databases
    with _locked(folder):
        if method == "embedding":
            if Path(args.vector_root).resolve() != folder.resolve():
                raise ValueError("Wrong vector cache directory")
        def build():
            with original(args, bundle, runtime):
                pass
        paths, weights = _prepare(root, dataset, method, dbs, build)
    if method == "bm25":
        with closing(_DiskBM25(dbs, paths[0])) as engine:
            yield engine
    else:
        yield _MappedEmbedding(dbs, paths, weights, runtime.embedder(MODEL))


_TARGET = ContextVar("q4_retrieval", default=None)
_GATE = Lock()
_USERS = 0


@contextmanager
def persistent(root, dataset, method):
    """Scope the factory override to the calling context. Other threads retain their original factory."""
    global _USERS
    _directory(root, dataset, method)
    with _GATE:
        if not _USERS:
            original = adapters.create

            @wraps(original)
            def dispatch(args, bundle, runtime):
                target = _TARGET.get()
                if target is None:
                    return original(args, bundle, runtime)
                return _cached(original, target, args, bundle, runtime)

            adapters.create = dispatch
        _USERS += 1
        factory = adapters.create
    token = _TARGET.set((Path(root), dataset, method))
    try:
        yield
    finally:
        _TARGET.reset(token)
        with _GATE:
            _USERS -= 1
            if not _USERS:
                adapters.create = factory.__wrapped__
