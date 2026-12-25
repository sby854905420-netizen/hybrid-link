"""Four-channel retrieval over one complete candidate catalog."""
from collections import defaultdict
import json
import re
import sqlite3

import numpy as np

from tool import dense
from tool.knowledge import FIELDS, clean_hint, definition

EXCERPTS_PER_VIEW = 3
VIEWS = ("column", "table", "database")


def _text(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return "" if value is None else str(value).strip()


def _terms(value):
    parts = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", value)
    return re.findall(r"[^\W_]+", parts.casefold())


def documents(databases, knowledge):
    """Build view-specific (database ID, text) pairs in catalog order."""
    return catalog_documents(databases, knowledge)[0]


def catalog_documents(databases, knowledge):
    """Keep a display row aligned with each rule embedding, including multiline definitions."""
    docs = defaultdict(list)
    rule_lines = []
    for db in databases:
        name, tables = db["db_id"], db["table_names"]
        summary = "Database: " + name.replace("_", " ") + "\nTables: " + ", ".join(tables)
        docs["database"].append((name, summary))
        sparse = [name, *tables]
        grouped = defaultdict(list)
        for j, (i, col) in enumerate(db["column_names"]):
            if i < 0 or col == "*":
                continue
            grouped[i].append(col)
            sparse.append(col)
            body = ["Table: " + _text(tables[i]), "Column: " + _text(col)]
            for key, label in [("column_descriptions", "Description"),
                               ("value_descriptions", "Value descriptions")]:
                detail = _text(db[key][j]) if key in db else ""
                if detail:
                    body.append(f"{label}: {detail}")
                    sparse.append(detail)
            docs["column"].append((name, "\n".join(body)))
        for i, table in enumerate(tables):
            body = "Table: " + table + "\nColumns: " + ", ".join(grouped[i])
            docs["table"].append((name, body))
        for entry in knowledge.get(name, []):
            rule = "\n".join(_text(clean_hint(entry.get(k))) for k in FIELDS)
            if rule.strip():
                docs["rule"].append((name, rule))
                rule_lines.append(definition(entry) + "|")
                sparse.append(rule)
        docs["bm25"].append((name, " ".join(sparse)))
    return dict(docs), rule_lines


def normalize(scores):
    shifted = scores - scores.min()
    span = shifted.max()
    return shifted / span if span > 0 else np.zeros_like(scores)


class BM25Index:
    """Score every document, preserving input order and zeroes for nonmatches."""

    def __init__(self, texts):
        self.size = len(texts)
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE VIRTUAL TABLE corpus USING fts5(body,tokenize='porter unicode61')")
        self.conn.executemany("INSERT INTO corpus(body) VALUES(?)",
                              [(" ".join(_terms(t)),) for t in texts])
        self.conn.commit()

    def close(self):
        self.conn.close()

    def __call__(self, query):
        scores = np.zeros(self.size)
        terms = dict.fromkeys(_terms(query))
        if terms:
            expr = " OR ".join(f'"{term}"' for term in terms)
            sql = "SELECT rowid, -bm25(corpus) FROM corpus WHERE corpus MATCH ?"
            for i, value in self.conn.execute(sql, (expr,)):
                scores[i - 1] = value
        return scores


class CatalogIndex:
    """Use normalized vectors in exactly the same order as the corresponding documents."""

    def __init__(self, docs, embeddings, *, rule_lines=None):
        self.docs = docs
        if rule_lines is not None and len(rule_lines) != len(docs.get("rule", [])):
            raise ValueError("Rule text and embedding counts differ")
        self.rule_lines = rule_lines
        self.names = [db for db, _ in docs["bm25"]]
        self.index = {name: i for i, name in enumerate(self.names)}
        if len(self.index) != len(self.names) or len(self.names) < 5:
            raise ValueError("Expected at least five databases with distinct IDs")
        self.matrices = {}
        self.members = {}
        for view in (*VIEWS, "rule"):
            if view == "rule" and view not in docs:
                continue
            if not docs.get(view):
                raise ValueError(f"Missing {view} documents")
            mat = np.asarray(embeddings[view], dtype=np.float32)
            if mat.ndim != 2 or len(mat) != len(docs[view]):
                raise ValueError(f"Misaligned {view} vectors")
            if not np.allclose(np.linalg.norm(mat, axis=1), 1, atol=1e-5):
                raise ValueError(f"Expected normalized {view} vectors")
            self.matrices[view] = dense.index(mat)
            self.members[view] = np.array([self.index[db] for db, _ in docs[view]])
        if set(self.members["database"]) != set(self.index.values()):
            raise ValueError("Missing database summary")
        self.sparse = BM25Index([text for _, text in docs["bm25"]])

    def close(self):
        self.sparse.close()

    def excerpt(self, db, sims):
        def best(view, lines=None):
            if view not in sims:
                return []
            indices = np.flatnonzero(self.members[view] == self.index[db])
            positions = np.argsort(-sims[view][indices], kind="stable")[:EXCERPTS_PER_VIEW]
            return [self.docs[view][i][1] if lines is None else lines[i] for i in indices[positions]]

        tables = [s.splitlines()[0].removeprefix("Table: ") for s in best("table")]
        fields = [".".join(v.split(": ", 1)[-1] for v in s.splitlines()[:2]) for s in best("column")]
        excerpt = db + " | Tables: " + ", ".join(tables) + " | Fields: " + ", ".join(fields)
        rules = best("rule", self.rule_lines)
        if not rules:
            return excerpt
        if self.rule_lines is not None:
            return "\n".join([excerpt, f"Most relevant knowledge for database {db}:",
                              "knowledge|description|definition|", *rules])
        return excerpt + " | Metrics: " + ", ".join(s.splitlines()[0] for s in rules)
