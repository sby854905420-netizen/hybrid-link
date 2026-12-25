"""Content-addressed retrieval indexes."""
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from config import BGE_MODEL_NAME, MODEL_REVISIONS, PROJECT_ROOT
from tool.json_utils import atomic_write_json, load_json
from tool.provenance import sha256

DIM = 1024
BLOCK = 512  # multiple of the pinned encoder's 32-item batch size


def folder(root, dataset, method):
    return root / "indexes" / "retrieval" / dataset / method


def publish(root, dataset, method, paths, **metadata):
    base = folder(root, dataset, method)
    files = []
    for path in paths:
        if path.parent != base or path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError("Invalid persistent index path")
        files.append(dict(name=path.name, size=path.stat().st_size, sha256=sha256(path)))
    if not files:
        raise ValueError("No persisted files")
    atomic_write_json(base/"ready.json", dict(dataset=dataset, method=method, files=files, **metadata))


def signature(method, dataset, docs):
    h = hashlib.sha256()
    for doc in docs:
        b = doc.encode("utf8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return dict(format_version=1, dataset=dataset, method=method, rows=len(docs), dim=DIM,
                documents=h.hexdigest(), model=BGE_MODEL_NAME, revision=MODEL_REVISIONS[BGE_MODEL_NAME],
                encoding="CLS-fp32-l2-512", vllm=version("vllm"),
                encoder=sha256(PROJECT_ROOT/"tool/llm/embedding_model_loader.py"))


def matrix(root, dataset, method, docs, encode, progress=None):
    """One builder per corpus, including when precomputation and generation overlap."""
    if not docs or method not in ("link", "autolink"):
        raise ValueError("Invalid BGE corpus")
    base = folder(root, dataset, method)
    base.mkdir(parents=True, exist_ok=True)
    spec = signature(method, dataset, docs)
    key = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    path = base / f"columns-{key}.npy"
    with (base / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            meta = load_json(base/"ready.json")
            entry, = meta["files"]
            if (meta["signature"] == spec and entry["name"] == path.name
                    and not path.is_symlink() and entry["size"] == path.stat().st_size
                    and entry["sha256"] == sha256(path)):
                saved = np.load(path, mmap_mode="r", allow_pickle=False)
                if saved.shape == (len(docs), DIM) and saved.dtype == np.float32 and saved.flags.c_contiguous:
                    return saved
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            pass
        # Ignore incomplete artifacts. Never overwrite bytes mapped by a reader.
        with tempfile.NamedTemporaryFile(dir=base, prefix=".building-", delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            out = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(len(docs), DIM))
            for start in range(0, len(docs), BLOCK):
                batch = docs[start:start+BLOCK]
                x = np.asarray(encode(batch), dtype=np.float32)
                if x.shape != (len(batch), DIM) or not np.isfinite(x).all():
                    raise ValueError("Invalid BGE matrix")
                out[start:start+len(batch)] = x
                if progress:
                    progress(start+len(batch))
            out.flush()
            del out
            with temporary.open("rb") as f:
                os.fsync(f.fileno())
            os.replace(temporary, path)
            publish(root, dataset, method, [path], signature=spec)
        finally:
            temporary.unlink(missing_ok=True)
        return np.load(path, mmap_mode="r", allow_pickle=False)
