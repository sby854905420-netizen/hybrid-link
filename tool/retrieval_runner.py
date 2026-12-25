"""Paper Top-20 BM25 and embedding runs with isolated persistent indexes."""
from importlib.metadata import version
from types import SimpleNamespace

from config import EMBEDDING_MODEL_NAME, MODEL_REVISIONS, QWEN_EMBEDDING_ENCODING
from tool.disk_indexes import publish
from tool.experiment import baseline
from tool.json_utils import load_json, atomic_write_json
from tool.prediction_store import validate_prediction_file
from tool.protocol import PROFILE, directory
from tool.provenance import inputs, sha256
from tool.q4_catalog import CAMPAIGN
from tool.static_indexes import persistent, prepare


def run(root, bundle, method):
    from tool.runtime import Runtime
    if method not in {'bm25', 'embedding'}:
        raise ValueError(method)
    name = bundle.name
    folder = directory(name, method, root=root)
    folder.mkdir(parents=True, exist_ok=True)
    k = PROFILE['retrieval_top_k']
    args = SimpleNamespace(method=method, dataset=name, k=k,
                           vector_root=root / "indexes" / "retrieval" / name / method)
    spec = dict(method=method, dataset=name, k=k, campaign=CAMPAIGN,
                inputs=inputs(bundle), ids=[q["id"] for q in bundle.questions])
    if method == "embedding":
        spec.update(embedding=EMBEDDING_MODEL_NAME, embedding_revision=MODEL_REVISIONS[EMBEDDING_MODEL_NAME],
                    embedding_encoding=QWEN_EMBEDDING_ENCODING, vllm=version("vllm"))
    metadata = folder / "run.json"
    out, seal = folder / "prediction.json", folder / "sealed.json"
    if metadata.exists() and load_json(metadata) != spec:
        raise ValueError("Run settings changed")
    if not seal.exists():
        atomic_write_json(metadata, spec)
        runtime = Runtime()
        try:
            with persistent(root, name, method):
                baseline(args, bundle, out, runtime)
        finally:
            runtime.close()
        rows = validate_prediction_file(out)["predictions"]
        if [(x["id"], x["question"]) for x in rows] != [(q["id"], q["question"]) for q in bundle.questions]:
            raise ValueError("Prediction order mismatch")
        atomic_write_json(seal, dict(count=len(rows), sha256=sha256(out)))
    if load_json(seal) != dict(count=len(bundle.questions), sha256=sha256(out)):
        raise ValueError("Prediction checksum mismatch")
    publish(root, name, method, prepare(root, name, method, bundle.databases))
