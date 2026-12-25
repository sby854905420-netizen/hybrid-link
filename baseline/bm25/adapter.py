"""Independent database retrieval and within-database column retrieval."""
import json
import re
import sqlite3

from tool.catalog import physical
from tool.retrieval import fields as column_fields, TwoStage
from tool.indexes import lookup


def words(value):
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", value or "")
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def expression(question, evidence):
    stop = {"the", "and", "with", "from", "into", "among", "using"}
    tokens = [t for t in words(question + " " + evidence).split() if t not in stop]
    return " OR ".join(f'"{t}"' for t in tokens[:40])


class BM25(TwoStage):
    def __init__(self, databases, k, *, index=None):
        if k < 1:
            raise ValueError("Positive budget required")
        self.k = k
        self.conn = sqlite3.connect(":memory:")
        self.tables = {db["db_id"]: f"cols{i}" for i, db in enumerate(databases)}
        self.names = list(self.tables)
        self.columns = {db["db_id"]: [(t, c) for _, t, c in physical(db)] for db in databases}
        if index is None or not hasattr(self.conn, "serialize"):
            self._build(databases)
            return
        import numpy as np
        docs = [json.dumps([db["db_id"], db["table_names"], db["column_names"],
                            db["column_descriptions"], db.get("value_descriptions")],
                           ensure_ascii=False) for db in databases]

        def build():
            self._build(databases)
            return dict(database=np.frombuffer(self.conn.serialize(), dtype=np.uint8))

        database = index.resolve("fts", docs, build, load=lambda data: data["database"])
        with lookup():
            self.conn.deserialize(database.tobytes())

    def _build(self, databases):
        self.create("db")
        for i, db in enumerate(databases):
            name = db["db_id"]
            idx = f"cols{i}"
            self.create(idx)
            fields = []
            for pos, t, c in physical(db):
                fields.append(tuple(map(words, column_fields(db, pos, t, c))))
            self.conn.executemany(f"INSERT INTO {idx} VALUES (?,?,?,?)", fields)
            doc = [" ".join(row[j] for row in fields) for j in range(3)]
            doc.append(" ".join(map(words, db["table_names"])))
            self.conn.execute("INSERT INTO db VALUES (?,?,?,?)", doc)
        self.conn.commit()

    def create(self, idx):
        self.conn.execute(f"CREATE VIRTUAL TABLE {idx} USING fts5(col, description, val, tbl)")

    def search(self, idx, query):
        if not query:
            return []
        sql = (f"SELECT rowid, -bm25({idx},2,3,1.5,0.5) AS score FROM {idx} "
               f"WHERE {idx} MATCH ? ORDER BY score DESC, rowid")
        return [(i - 1, score) for i, score in self.conn.execute(sql, (query,))]

    query = staticmethod(expression)

    @lookup()
    def databases_for(self, query):
        return [(self.names[i], score) for i, score in self.search("db", query)]

    @lookup()
    def columns_for(self, db, query):
        return self.search(self.tables[db], query)

    def close(self):
        self.conn.close()
