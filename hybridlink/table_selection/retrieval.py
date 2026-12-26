"""Wide retrieval in one predicted database."""
from contextlib import closing
from functools import cache

import numpy as np
from tool import dense

from ..sparse import BM25Index
from ..database_selection.catalog import _text, normalize

HINT_LIMIT = 10
TABLE_LIMIT = 9  # Per retrieval channel and query, before union and one-hop expansion.


def top(scores, k):
    return np.argsort(-scores, kind="stable")[:k]


class TableIndex:
    def __init__(self, db, catalog):
        self.names = db["table_names"]
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Expected distinct table names in a nonempty database")
        self.columns = {}
        self.owners = []
        texts = [[name] for name in self.names]
        for j, (i, col) in enumerate(db["column_names"]):
            if i < 0 or col == "*":
                continue
            self.columns[j] = (self.names[i], col)
            self.owners.append(i)
            texts[i].append(col)
            for key in ("column_descriptions", "value_descriptions"):
                if key in db:
                    texts[i].append(_text(db[key][j]))
        self.edges = list(dict.fromkeys(
            (*self.columns[a], *self.columns[b]) for a, b in db.get("foreign_keys", [])
        ))
        # Reuse the routing embeddings in catalog order, including the public definitions.
        db_idx = catalog.index[db["db_id"]]
        self.tables = catalog.matrices["table"][catalog.members["table"] == db_idx]
        self.fields = catalog.matrices["column"][catalog.members["column"] == db_idx]
        self.table_index = dense.index(self.tables)
        self.field_index = dense.index(self.fields)
        self.rules = []
        self.vectors = []
        if "rule" in catalog.members:
            rows = np.flatnonzero(catalog.members["rule"] == db_idx)
            self.rules = [catalog.docs["rule"][i][1].strip() for i in rows]
            self.vectors = catalog.matrices["rule"][rows]
        self.rule_index = BM25Index(self.rules) if self.rules else None
        self.sparse = BM25Index([" ".join(parts) for parts in texts])

    def close(self):
        self.sparse.close()
        if self.rule_index:
            self.rule_index.close()

    def evidence(self, question, hint, vector):
        """A direct hint participates as one document in the same hybrid ranking."""
        texts, vectors = self.rules, self.vectors
        if hint:
            texts = [hint, *texts]
            vectors = np.vstack([vector(hint), *vectors])
            with closing(BM25Index(texts)) as search:
                lexical = search(question)
        elif self.rule_index:
            lexical = self.rule_index(question)
        else:
            return ""
        similarity = dense.dot(dense.index(vectors), vector(question))
        scores = (normalize(lexical.astype(np.float32)) + normalize(similarity)) / 2
        return "\n\n".join(texts[i] for i in top(scores, HINT_LIMIT))

    def channels(self, text, vector):
        best = np.full(len(self.names), -1.0)
        np.maximum.at(best, self.owners, dense.dot(self.field_index, vector))
        return self.sparse(text), dense.dot(self.table_index, vector), best

    def seeds(self, channels, *, limit=TABLE_LIMIT):
        sparse, *dense = channels
        matched = {self.names[i] for i in top(sparse, limit) if sparse[i] > 0}
        return matched | {self.names[i] for scores in dense for i in top(scores, limit)}

    def queries(self, question, hint, encode):
        """Share query vectors between table and column retrieval for this question."""
        @cache
        def vector(text):
            # The merged text of a singleton hint is the hint itself.
            row = np.asarray(encode([text])[0], dtype=np.float32)
            if row.ndim != 1 or not np.isclose(np.linalg.norm(row), 1, atol=1e-5):
                raise ValueError("Expected a normalized query embedding")
            return row

        queries = [(question, vector(question))]
        context = self.evidence(question, hint, vector)
        if context:
            queries.append((context, vector(context)))
        return queries

    def candidates(self, queries, *, limit=TABLE_LIMIT):
        base = self.channels(*queries[0])
        direct = self.seeds(base, limit=limit)
        for query in queries[1:]:
            direct.update(self.seeds(self.channels(*query), limit=limit))
        # Never expand from newly added neighbors. Only the original question orders the pool.
        pool = direct.copy()
        for left, _, right, _ in self.edges:
            if left in direct or right in direct:
                pool.update((left, right))
        scores = np.mean([normalize(s) for s in base], axis=0)
        return [self.names[i] for i in top(scores, len(scores)) if self.names[i] in pool]
