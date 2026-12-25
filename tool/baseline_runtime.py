"""Shared retrieval adapters. All text generation runs through qwen4_api."""
from contextlib import contextmanager
from config import EMBEDDING_MODEL_NAME


class ContextExceeded(ValueError):
    pass


@contextmanager
def create(args, bundle, runtime):
    from tool.indexes import VectorCache
    dbs = bundle.databases
    if args.method == "bm25":
        from contextlib import closing
        from baseline.bm25.adapter import BM25
        with closing(BM25(dbs, args.k)) as engine:
            yield engine
        return

    import numpy as np
    if args.method != "embedding":
        raise ValueError(args.method)
    name = EMBEDDING_MODEL_NAME
    index = VectorCache(args.vector_root, name)
    embedder = runtime.embedder(name)

    def encode(texts):
        return np.asarray(embedder.encode(texts, convert_to_list=False), dtype=np.float32)

    from baseline.embedding.adapter import Embedding
    yield Embedding(dbs, args.k, encode=encode, tokenizer=embedder.tokenizer, index=index)
