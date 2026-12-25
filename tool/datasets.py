"""One data contract for every method. Only scoring opens targets.json."""
from dataclasses import dataclass
from pathlib import Path

from tool.prediction_store import canonical_sql_dialect
from tool.json_utils import load_json

DATASETS = ("Spider2", "BIRD", "MMQA", "LiveSQLBench")


def validate_databases(dbs):
    names = {d["db_id"] for d in dbs}
    if not names or len(names) != len(dbs):
        raise ValueError("Missing or repeated database")
    for d in dbs:
        n = len(d["column_names"])
        if not n or any(len(d[k]) != n for k in ("column_types", "column_descriptions")):
            raise ValueError(f"Misaligned columns in {d['db_id']}")
        for i, col in d["column_names"]:
            if (i, col) != (-1, "*") and not 0 <= i < len(d["table_names"]):
                raise ValueError(f"Invalid table index in {d['db_id']}")
    return names


def validate(dbs, questions, targets=None):
    names = validate_databases(dbs)
    ids = [q["id"] for q in questions]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Missing or repeated questions")
    for q in questions:
        if (set(q) != {"id", "question", "external_knowledge"} or not q["question"].strip()
                or not isinstance(q["id"], str) or not q["id"]):
            raise ValueError("Unexpected question format or label leakage")
    if targets is not None:
        if [t["id"] for t in targets] != ids or any(t["db_id"] not in names for t in targets):
            raise ValueError("Inconsistent references or missing candidate database")


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    databases: list[dict]
    db_by_id: dict[str, dict]
    db_counts: dict[str, int]
    questions: list[dict]
    summaries: dict[str, str] | None
    dialect: str
    knowledge: dict[str, list[dict]]
    base: Path


def load_dataset(name, *, root, questions, include_summaries=False):
    dbs = load_json(root / "db_info.json")
    validate(dbs, questions)
    by_id = {d["db_id"]: d for d in dbs}
    for db in by_id:
        if not isinstance(db, str) or not db.strip() or "/" in db or db in (".",".."):
            raise ValueError("Expected simple database identifiers")
    counts = {key: sum(i >= 0 and col != "*" for i,col in d["column_names"])
              for key,d in by_id.items()}
    if not all(counts.values()):
        raise ValueError("Each database needs at least one physical column")
    summaries = None
    if include_summaries:
        summaries = load_json(root / "summaries.json")
        if set(summaries) != set(by_id) or not all(isinstance(v, str) and v.strip()
                                                   for v in summaries.values()):
            raise ValueError("Missing or invalid database summaries")
    knowledge = {}
    if name == "LiveSQLBench" or (root/"knowledge.json").exists():
        knowledge = load_json(root/"knowledge.json")
        if not set(knowledge) <= set(by_id) or not all(
                isinstance(rows,list) and all(isinstance(r,dict) for r in rows)
                for rows in knowledge.values()):
            raise ValueError("Invalid database knowledge")
        if name == "LiveSQLBench" and (set(knowledge)!=set(by_id) or not all(knowledge.values())):
            raise ValueError("Missing LiveSQLBench knowledge")
    return DatasetBundle(name, dbs, by_id, counts, questions, summaries,
                         canonical_sql_dialect(name), knowledge, root)


def load_databases(path):
    rows = load_json(path)
    validate_databases(rows)
    return rows
