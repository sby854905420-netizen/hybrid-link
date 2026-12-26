"""Lexical retrieval within a selected database for table and column linking."""
import re
import sqlite3

import numpy as np


def _terms(value):
    parts = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", value)
    return re.findall(r"[^\W_]+", parts.casefold())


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
