"""Shared physical identifiers only. Each method builds its own retrieval index."""
from dataclasses import dataclass
import json
import numpy as np
from tool.catalog import physical
from tool.indexes import lookup


@dataclass(frozen=True)
class Column:
    db: str
    table: str
    name: str
    dtype: str
    description: str
    samples: tuple

    @property
    def key(self):
        return self.db, self.table, self.name

    @property
    def qualified(self):
        from tool.prediction_store import split_qualified_identifier
        parts = split_qualified_identifier(self.table)
        if len(parts) == 3 and parts[0].strip('"').casefold() == self.db.casefold():
            return self.table
        return f"{self.db}.{self.table}"


def columns(databases):
    for db in databases:
        for i, t, name in physical(db):
            desc = db["column_descriptions"][i] or ""
            if not isinstance(desc, str):
                desc = json.dumps(desc, sort_keys=True, ensure_ascii=False)
            rows = (db.get("sample_rows") or {}).get(t) or []
            values = tuple(row[name] for row in rows if isinstance(row, dict) and name in row)
            yield Column(db["db_id"], t, name, db["column_types"][i], desc, values)


def final(keys):
    keys = list(dict.fromkeys(keys))
    return dict(tables=[dict(db_id=d, table=t) for d, t in dict.fromkeys(k[:2] for k in keys)],
                columns=[dict(db_id=d, table=t, column=c) for d, t, c in keys])


@lookup()
def rank(scores, allowed, k):
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite retrieval score")
    indices = np.asarray(allowed, dtype=int)
    return indices[np.argsort(-scores[indices], kind="stable")[:k]].tolist()
