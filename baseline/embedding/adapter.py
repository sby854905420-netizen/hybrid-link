"""HybridLink's two retrieval stages, scored by cosine similarity instead of FTS5."""
from collections import defaultdict
import json
import numpy as np

from tool.catalog import physical
from tool.dense import dot
from tool.indexes import vectors
from tool.retrieval import TwoStage, fields


def document(values):
    return "\n".join(f"{label}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)}"
                     for label, v in zip(("column", "description", "value", "table"), values) if v)


def chunks(docs, tokenizer, budget=8192):
    """Never split a column description between database chunks."""
    group, size = [], 0
    for text in docs:
        length = len(tokenizer.encode(text, add_special_tokens=False)) + 2
        if group and size + length > budget:
            yield "\n\n".join(group), len(group)
            group, size = [], 0
        group.append(text)
        size += length
    if group:
        yield "\n\n".join(group), len(group)


class Embedding(TwoStage):
    def __init__(self, databases, k, *, encode, tokenizer, index=None):
        self.k, self.encode = k, encode
        self.names = [db["db_id"] for db in databases]
        self.columns, self.slices = {}, {}
        docs, groups, counts = [], [], defaultdict(list)
        for db in databases:
            name = db["db_id"]
            start = len(docs)
            self.columns[name] = []
            for pos, table, column in physical(db):
                self.columns[name].append((table, column))
                docs.append(document(fields(db, pos, table, column)))
            self.slices[name] = slice(start, len(docs))
            for text, weight in chunks(docs[start:], tokenizer):
                counts[name].append((len(groups), weight))
                groups.append(text)
        blocks = vectors(index, "db-chunks", groups, encode)
        means = []
        for name in self.names:
            ids, weights = zip(*counts[name])
            mean = np.average(blocks[list(ids)], weights=weights, axis=0)
            norm = np.linalg.norm(mean)
            if not np.isfinite(norm) or not norm:
                raise ValueError("Invalid database vector")
            means.append(mean / norm)
        self.db_vectors = np.asarray(means, dtype=np.float32)
        self.vectors = vectors(index, "columns", docs, encode)

    def query(self, question, evidence):
        return self.encode([question + (" " + evidence if evidence else "")])[0]

    def databases_for(self, query):
        scores = dot(self.db_vectors, query)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite database score")
        return zip(self.names, scores.tolist())

    def columns_for(self, db, query):
        scores = dot(self.vectors[self.slices[db]], query)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite column score")
        return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:self.k]]
