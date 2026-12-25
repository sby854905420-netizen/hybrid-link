"""Q4 disk-backed retrieval. Keep query encoding and each agent's ranking semantics."""
from contextlib import contextmanager
import heapq

import numpy as np

from tool.disk_indexes import matrix
from tool import dense


class MappedFlatL2:
    """FAISS flat exhaustive L2 over a read-only matrix, without IndexFlat.add's RAM copy."""
    def __init__(self, vectors):
        self.vectors = dense.index(vectors)
        self.ntotal, self.d = vectors.shape

    def search(self, query, k):
        if not isinstance(self.vectors,np.ndarray):
            return dense.l2(self.vectors,query,k)
        import faiss
        return faiss.knn(query, self.vectors, k, metric=faiss.METRIC_L2)


def top_k(query, vectors, allowed, k):
    """LlamaIndex default cosine, heap order and ties, skipping two full gather copies."""
    from llama_index.core.indices.query.embedding_utils import default_similarity_fn
    heap = []
    scores = None if isinstance(vectors,np.ndarray) else dense.cosine(vectors,query)
    for i in allowed:
        score = default_similarity_fn(query, vectors[i]) if scores is None else float(scores[i])
        heapq.heappush(heap, (score, i))
        if k and len(heap) > k:
            heapq.heappop(heap)
    return sorted(heap, key=lambda x: x[0], reverse=True)


async def mapped_retrieve(self, query):
    from llama_index.core.schema import NodeWithScore, TextNode
    if not self.allowed:
        return []
    results = top_k(self.run.encode([query])[0], self.run.vectors, self.allowed, self.similarity_top_k)
    return [NodeWithScore(score=float(score), node=TextNode(
        id_=str(i), text=self.run.docs[i],
        metadata=dict(self.index.ref_doc_info[str(i)].metadata, ordinal=i)))
        for score, i in results]


@contextmanager
def persistent_agents(root, dataset, method):
    """Scope adapter bindings to the single-method CLI, including all its seed workers."""
    if method not in ("link", "autolink"):
        yield
        return
    from baseline.autolink import q4_agents as agents
    original = agents.build
    if method == "link":
        from baseline.linkalign.q4_upstream import _Retriever
        target, attr, implementation = _Retriever, "aretrieve", mapped_retrieve
    else:
        def init_index(self, index):
            self.index = MappedFlatL2(matrix(root, dataset, method, self.docs, self.encode))
        target, attr, implementation = agents._GlobalAutoLink, "init_index", init_index

    def build(name, bundle, encode, explorer=None):
        if name != method or bundle.name != dataset:
            raise ValueError("Unexpected retrieval corpus")
        if name == "link":
            # LinkRun encodes its catalog in the constructor. After construction
            # the original validated encoder is used exclusively for queries.
            loading = True

            def cached(texts):
                return matrix(root, dataset, name, texts, encode) if loading else encode(texts)

            engine = original(name, bundle, cached, explorer=explorer)
            engine.vectors = dense.index(engine.vectors)
            loading = False
        else:
            engine = original(name, bundle, encode, explorer=explorer)
        # The runtime constructs the query model lazily. An empty batch loads it
        # outside per-question timing, without embedding any document on a hit.
        encode([])
        return engine

    previous = getattr(target, attr)
    try:
        setattr(target, attr, implementation)
        agents.build = build
        yield
    finally:
        agents.build = original
        setattr(target, attr, previous)
