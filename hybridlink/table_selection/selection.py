"""Positive table selection and balanced completion inside the retrieval pool."""
from collections import defaultdict

from ..database_selection.catalog import documents
from ..knowledge import clean_hint
from ..selection_prompt import request_names
from .prompt_v3 import SchemaPrompt
from .retrieval import TableIndex


def complete_tables(candidates, selected, edges):
    """Add the first ranked table touching at least two distinct original selections."""
    anchors = set(selected)
    if not anchors.issubset(candidates):
        raise ValueError("Selected table outside the candidate pool")
    neighbors = defaultdict(set)
    for (left, _), (right, _) in edges:
        if left in anchors:
            neighbors[right].add(left)
        if right in anchors:
            neighbors[left].add(right)
    extra = next((t for t in candidates if t not in anchors and len(neighbors[t]) >= 2), None)
    return [t for t in candidates if t in anchors or t == extra]


class TableSelector:
    """Reuse a DatabaseSelector's index. The judge lists tables to keep."""

    def __init__(self, catalog, router, judge, samples=None):
        self.knowledge = catalog.get("knowledge") or {}
        if documents(catalog["databases"], self.knowledge) != router.index.docs:
            raise ValueError("Routing and table selection must use the same catalog")
        self.databases = {db["db_id"]: db for db in catalog["databases"]}
        self.router = router
        self.judge = judge
        self.samples = samples or {}
        self.cache = {}

    def index(self, db_id):
        if db_id not in self.cache:
            db = self.databases[db_id]
            schema = SchemaPrompt(db, self.samples.get(db_id))
            self.cache[db_id] = TableIndex(db, self.router.index), schema
        return self.cache[db_id]

    def prepare(self, db_id, question, hint="", *, queries=None):
        """Render only the ranked pool, including the initial one-hop expansion."""
        index, schema = self.index(db_id)
        if queries is None:
            queries = index.queries(question, clean_hint(hint or "").strip(), self.router.encode)
        return schema.prepare("table", question, index.candidates(queries), hint=hint,
                              knowledge=self.knowledge.get(db_id, ()))

    def select(self, db_id, question, hint="", *, queries=None, trace=None):
        names, prompt = self.prepare(db_id, question, hint, queries=queries)
        chosen = request_names(self.judge, prompt, names)
        tables = complete_tables(names, chosen, self.index(db_id)[1].edges)
        if trace is not None:
            trace.update(table_candidates=names, selected_tables=chosen, completed_tables=tables)
        return tables

    def close(self):
        for index, _ in self.cache.values():
            index.close()
        self.cache.clear()
