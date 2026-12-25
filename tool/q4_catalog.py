"""Read-only repairs of known encoding defects for the Qwen4 study only."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import re

from tool.knowledge import FIELDS, clean_hint
from tool.prompt_text import SPIDER_SAMPLE_END

CAMPAIGN = "qwen4-35b-a3b"
_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\ufffd]")
_PUNCTUATION = {n: bytes([n]).decode("cp1252") for n in (0x92, 0x93, 0x94, 0x95, 0x96)}
# Source: the CURRENCY_CODE fields alongside these exact amounts in the
# archeology_scan_large_template tables in postgre_table_dumps_large.zip.
_AMOUNTS = {
    ("shipping_log", "shipping_cost"): {"\ufffd 1,250.00": "EUR 1,250.00"},
    ("project_institution_partnership", "FinancialContributionAmount"): {
        "\ufffd 150,000.00": "EUR 150,000.00", "\ufffd 20,000.00": "EUR 20,000.00",
        "\ufffd 500,000.00": "EUR 500,000.00", "\ufffd 75,000.00": "EUR 75,000.00",
        "\ufffd\ufffd10,000.00": "GBP 10,000.00", "\ufffd\ufffd80,000.00": "CNY 80,000.00",
    },
}


def _check(value, label, path=()):
    if isinstance(value, str):
        if (label == "Spider2/META_KAGGLE" and
                path == ("sample_rows", "META_KAGGLE.META_KAGGLE.DATASETTASKS", 2, "Description") and
                value.endswith(SPIDER_SAMPLE_END)):
            value = value[:-2]  # Validate the prefix only. The catalog stays unchanged.
        if bad := _INVALID.search(value):
            raise ValueError(f"Unresolved U+{ord(bad[0]):04X} in Qwen4 {label}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check(key, label)
            _check(item, label, path + (key,))
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            _check(item, label, path + (i,))


def _sample(text):
    # The MMQA converter read the SQLite UTF-8 bytes as Latin-1. Repair only
    # complete, reversible strings in sample cells, never identifiers or SQL.
    if not isinstance(text, str) or text.isascii():
        return text
    try:
        return text.encode("latin1").decode("utf8")
    except UnicodeError:
        return text


def _database(name, source):
    db = dict(source)
    key = db["db_id"]
    if name == "BIRD" or (name == "LiveSQLBench" and key == "archeology_scan_large"):
        for field in ("column_descriptions", "value_descriptions"):
            values = db.get(field)
            if not values:
                continue
            db[field] = list(values)
            for i, text in enumerate(values):
                if not isinstance(text, str):
                    continue
                tid, column = db["column_names"][i]
                table = db["table_names"][tid] if tid >= 0 else None
                if name == "BIRD":
                    text = text.translate(_PUNCTUATION)
                    if (key, table, column, field) == ("student_club", "zip_code", "type", "value_descriptions"):
                        text = re.sub(r"(?m)^\ufffd (?=Standard:|PO Box:|Unique:)", "• ", text)
                elif field == "column_descriptions":
                    for raw, restored in _AMOUNTS.get((table, column), {}).items():
                        text = text.replace(raw, restored)
                db[field][i] = text
    if name == "MMQA" and db.get("sample_rows"):
        db["sample_rows"] = deepcopy(db["sample_rows"])
        for rows in db["sample_rows"].values():
            for row in rows:
                if isinstance(row, dict):
                    for column, value in row.items():
                        row[column] = _sample(value)
    _check(db, f"{name}/{key}")
    return db


def project_databases(name, databases):
    return [_database(name, db) for db in databases]


def project_bundle(bundle):
    databases = project_databases(bundle.name, bundle.databases)
    knowledge = deepcopy(bundle.knowledge)
    for entries in knowledge.values():
        for row in entries:
            for field in FIELDS:
                if field in row:
                    row[field] = clean_hint(row[field])
    for field, value in (("knowledge", knowledge), ("summaries", bundle.summaries),
                         ("questions", bundle.questions)):
        _check(value, f"{bundle.name}/{field}")
    return replace(bundle, databases=databases, db_by_id={d["db_id"]: d for d in databases},
                   knowledge=knowledge)


def digest(data):
    """Match the UTF-8 bytes emitted by atomic_write_json, including its final LF."""
    return hashlib.sha256((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()).hexdigest()


