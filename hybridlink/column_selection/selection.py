"""Per-table Top-K union, candidate-only pruning and one-hop completion."""

import numpy as np
from tool import dense

from ..sparse import BM25Index
from ..database_selection.catalog import _text
from ..selection_prompt import parse_selected, request_names  # parse_selected is also used in replay scripts.
from ..table_selection.layout import examples, format_example
from ..table_selection.retrieval import top

K = 30  # Per table, query and retrieval channel, excluding structural keys.


def selected_columns(columns, chosen):
    """Wildcards apply only to the visible candidate pool."""
    selected = set(chosen)
    return {(t, c) for t, c in columns if t + ".*" in selected or t + "." + c in selected}


def tables_after_completion(tables, final_columns):
    """Keep the original table order and omit tables with no columns after key completion."""
    represented = {t for t, _ in final_columns}
    return [t for t in tables if t in represented]


def complete(kept, tables, primary, edges):
    """Restore keys within the supplied table scope, including pruned bridge tables."""
    scope = set(tables)
    original = {t for t, c in kept}
    if not original <= scope:
        raise ValueError("Column outside the selected tables")
    result = set(kept)
    for source, target in edges:
        if source[0] in original:
            result.add(source)
            if target[0] in scope:
                result.add(target)
        elif target[0] in original and source[0] in scope:
            result.update((source, target))
    reached = {t for t, c in result}
    expanded = reached - original
    result.update(key for key in primary if key[0] in reached)
    for source, target in edges:
        if source[0] != target[0] and source[0] in expanded and target[0] in expanded:
            result.update((source, target))
    return result


class ColumnIndex:
    def __init__(self, db, schema, vectors, samples):
        self.schema = schema
        self.primary = {(t, c) for t, cols in schema.pk.items() for c in cols}
        self.positions = {key: i for i, key in enumerate(schema.columns)}
        self.vectors = vectors
        docs = []
        for j, (i, name) in enumerate(db["column_names"]):
            if i < 0 or name == "*":
                continue
            table = db["table_names"][i]
            values = samples.get(table, {}).get(name)
            if values is None:
                values = examples(db.get("sample_rows", {}).get(table, []), name)
            details = [db[k][j] for k in ("column_descriptions", "value_descriptions") if k in db]
            docs.append(" ".join(map(_text, (name, *details, *map(format_example, values[:3])))))
        if len(docs) != len(vectors) or len(docs) != len(self.positions):
            raise ValueError("Physical column index mismatch")
        self.search = BM25Index(docs)

    def close(self):
        self.search.close()

    def prune(self, tables, queries, hint, knowledge, judge):
        """The LLM can only remove columns that appeared in the candidate pool."""
        pool = self.candidates(tables, queries)
        names, prompt = self.schema.prepare("column", queries[0][0], tables, hint=hint,
                                            knowledge=knowledge, columns=pool)
        removed = request_names(judge, prompt, names)
        return pool, set(pool) - selected_columns(pool, removed)

    def candidates(self, tables, queries, *, limit=K):
        scope = set(tables)
        if len(scope) != len(tables):
            raise ValueError("Duplicate table")
        columns = [key for t in tables for key in self.schema.tables[t]]
        if not columns:
            return []
        structural = set(self.primary)
        for left, right in self.schema.edges:
            if left[0] in scope and right[0] in scope:
                structural.update((left, right))
        keep = np.array([key in structural for key in columns])
        ids = np.array([self.positions[key] for key in columns])
        matrix = self.vectors[ids]
        ranks = [(self.search(text)[ids], dense.dot(matrix, vec)) for text, vec in queries]
        start = 0
        for table in tables:
            stop = start + len(self.schema.tables[table])
            pool = start + np.flatnonzero(~keep[start:stop])
            start = stop
            if len(pool) <= limit:
                keep[pool] = True
                continue
            for sparse, similarity in ranks:
                keep[pool[top(similarity[pool], limit)]] = True
                hits = pool[top(sparse[pool], limit)]
                keep[hits[sparse[hits] > 0]] = True
        return [key for key, chosen in zip(columns, keep) if chosen]
