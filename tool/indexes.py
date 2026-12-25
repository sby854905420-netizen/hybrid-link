import sqlite3
from contextlib import contextmanager

class IndexFailure(RuntimeError):
    """A static index failed during retrieval."""

@contextmanager
def lookup():
    # Restrict this scope to static index operations, never models or live SQL.
    try:
        yield
    except (ValueError, TypeError, IndexError, KeyError, FloatingPointError, sqlite3.DatabaseError) as exc:
        raise IndexFailure(str(exc)) from exc

def matrix_for(data, docs):
    matrix = data["matrix"]
    if matrix.ndim != 2 or len(matrix) != len(docs) or matrix.dtype.kind != "f":
        raise ValueError("Invalid index matrix")
    return matrix


@lookup()
def index_score(matrix, query):
    return matrix @ query


def vectors(index, name, docs, encode):
    if index is None:
        return encode(docs)
    return index.resolve(name, docs, lambda: dict(matrix=encode(docs)),
                         load=lambda data: matrix_for(data, docs))


class VectorCache:
    """Content-addressed normalized vectors shared across answer models."""
    def __init__(self, root, model_name):
        self.root = root
        self.model_name = model_name

    def resolve(self, name, docs, build, *, load):
        import hashlib
        import os
        import tempfile
        import numpy as np
        from config import MODEL_REVISIONS, EMBEDDING_MODEL_NAME, QWEN_EMBEDDING_ENCODING
        from importlib.metadata import version
        digest = hashlib.sha256((f"vllm-{version('vllm')}:native-pooling:v2:" + MODEL_REVISIONS[self.model_name]).encode())
        if self.model_name == EMBEDDING_MODEL_NAME:
            digest.update(QWEN_EMBEDDING_ENCODING.encode())
        for text in docs:
            raw = text.encode("utf8")
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{name}-{digest.hexdigest()}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                return load(dict(data))
        data = build()
        value = load(data)
        stream = tempfile.NamedTemporaryFile(dir=self.root, delete=False)
        try:
            with stream:
                np.savez(stream, **data)
            os.replace(stream.name, path)
        finally:
            from pathlib import Path
            Path(stream.name).unlink(missing_ok=True)
        return value
