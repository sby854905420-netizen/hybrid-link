"""Physical-column evaluation with table scoring before column selection."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence
from config import PROJECT_ROOT
from tool.datasets import load_databases
from tool.prediction_store import (normalize_snowflake_table_name, snowflake_identifier_key,
                                   split_qualified_identifier)
from evaluation.linking import complete_mean, expand, split_usage


def _normalize_identifier(value: Any) -> str:
    text = str(value or "").strip()
    for quote in ('"', "'", "`"):
        if (
            len(text) >= 2
            and text.startswith(quote)
            and text.endswith(quote)
            and text.count(quote) == 2
        ):
            return text[1:-1].strip()
    return text


def _normalize_gold_table(db_id: str, value: Any) -> str:
    """Convert a source ``DB.SCHEMA.TABLE`` name to ``SCHEMA.TABLE``.

    Unified prediction artifacts already store canonical table names with the
    outer database component removed.  Applying this conversion to prediction
    tables as well would incorrectly turn ``DB.TABLE`` into ``TABLE`` whenever
    a Spider2 database and schema share the same name.
    """

    table = _normalize_identifier(value)
    prefix = f"{db_id}."
    return table[len(prefix) :] if db_id and table.startswith(prefix) else table


class Spider2TableResolver:
    """Resolve Spider2 aliases to canonical ``SCHEMA.TABLE`` identifiers."""

    def __init__(self, table_names_by_db: Mapping[str, Sequence[str]]) -> None:
        self._full: dict[str, dict[tuple[str, ...], set[str]]] = {}
        self._canonical: dict[str, dict[tuple[str, ...], set[str]]] = {}
        self._basename: dict[str, dict[str, set[str]]] = {}
        for raw_db_id, raw_tables in table_names_by_db.items():
            db_id = str(raw_db_id).strip()
            if not db_id:
                continue
            full_index: dict[tuple[str, ...], set[str]] = {}
            canonical_index: dict[tuple[str, ...], set[str]] = {}
            basename_index: dict[str, set[str]] = {}
            for raw_table in raw_tables:
                full_table = str(raw_table).strip()
                full_key = snowflake_identifier_key(full_table)
                canonical_table = normalize_snowflake_table_name(db_id, full_table)
                canonical_key = snowflake_identifier_key(canonical_table)
                if not full_key or not canonical_key:
                    continue
                full_index.setdefault(full_key, set()).add(canonical_table)
                canonical_index.setdefault(canonical_key, set()).add(canonical_table)
                basename_index.setdefault(canonical_key[-1], set()).add(
                    canonical_table
                )
            self._full[db_id] = full_index
            self._canonical[db_id] = canonical_index
            self._basename[db_id] = basename_index

    def resolve(self, db_id: str, value: Any) -> str:
        table = _normalize_identifier(value)
        parts = split_qualified_identifier(value)
        key = snowflake_identifier_key(value)
        if not parts or not key or db_id not in self._full:
            return table

        if len(parts) >= 3:
            matches = self._full[db_id].get(key, set())
        elif len(parts) == 2:
            matches = self._canonical[db_id].get(key, set())
            if not matches:
                db_key = snowflake_identifier_key(db_id)
                if db_key and key[0] == db_key[0]:
                    matches = self._basename[db_id].get(key[-1], set())
        else:
            matches = self._basename[db_id].get(key[0], set())
        return next(iter(matches)) if len(matches) == 1 else table


def load_spider2_table_resolver(path: Path) -> Spider2TableResolver:
    payload = load_databases(path)
    table_names_by_db: dict[str, list[str]] = {}
    for index, entry in enumerate(payload):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Spider2 db_info row {index} is not an object: {path}")
        db_id = str(entry.get("db_id") or "").strip()
        table_names = entry.get("table_names")
        if not db_id or not isinstance(table_names, list):
            raise ValueError(f"Spider2 db_info row {index} has invalid table names.")
        table_names_by_db[db_id] = [str(table) for table in table_names]
    return Spider2TableResolver(table_names_by_db)


def gold_column_set(
    row: Mapping[str, Any],
    table_resolver: Spider2TableResolver | None = None,
) -> set[tuple[str, str, str]]:
    db_id = str(row["db_id"])
    result: set[tuple[str, str, str]] = set()
    for raw_table, raw_columns in row["columns_by_table"].items():
        if not isinstance(raw_columns, Sequence) or isinstance(raw_columns, (str, bytes)):
            continue
        table = (
            table_resolver.resolve(db_id, raw_table)
            if table_resolver is not None
            else _normalize_gold_table(db_id, raw_table)
        )
        for raw_column in raw_columns:
            column = _normalize_identifier(raw_column)
            if table and column:
                result.add((db_id, table, column))
    return result


def predicted_column_set(
    record: Mapping[str, Any] | None,
    table_resolver: Spider2TableResolver | None = None,
) -> set[tuple[str, str, str]]:
    if not record:
        return set()
    linking = record.get("schema_linking")
    final = linking.get("final") if isinstance(linking, Mapping) else None
    columns = final.get("columns") if isinstance(final, Mapping) else None
    if not isinstance(columns, list):
        return set()
    result: set[tuple[str, str, str]] = set()
    for item in columns:
        if not isinstance(item, Mapping):
            continue
        db_id = _normalize_identifier(item.get("db_id"))
        # The unified SL contract already stores tables as SCHEMA.TABLE for
        # Spider2 (and as TABLE for SQLite datasets).  Do not strip db_id a
        # second time here.
        table = (
            table_resolver.resolve(db_id, item.get("table"))
            if table_resolver is not None
            else _normalize_identifier(item.get("table"))
        )
        column = _normalize_identifier(item.get("column"))
        if db_id and table and column:
            result.add((db_id, table, column))
    return result


def _selected_databases(record: Mapping[str, Any] | None) -> list[str]:
    if not record:
        return []
    selection = record.get("database_selection")
    values = selection.get("selected_db_ids") if isinstance(selection, Mapping) else None
    if not isinstance(values, list):
        return []
    return [str(value) for value in values]


def _usage_value(record: Mapping[str, Any], key: str) -> float | None:
    usage = record.get("usage")
    total = usage.get("linking_total") if isinstance(usage, Mapping) else None
    value = total.get(key) if isinstance(total, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def column_metrics(gold, prediction, table_resolver=None, *, catalog=None):
    """Score physical columns and all required tables, including table-only dependencies."""
    if gold.get("columns_by_table") is None:
        return None
    expected = expand(gold_column_set(gold, table_resolver), catalog)
    if not expected:
        return None
    actual = expand(predicted_column_set(prediction, table_resolver), catalog)
    db = str(gold["db_id"])
    required = {(d,t) for d,t,_ in expected}
    for t in gold.get("tables") or []:
        name = table_resolver.resolve(db,t) if table_resolver else _normalize_gold_table(db,t)
        required.add((db,name))
    delivered = {(d,t) for d,t,_ in actual}
    final = ((prediction or {}).get("schema_linking") or {}).get("final") or {}
    for item in final.get("tables") or []:
        d, t = item["db_id"], item["table"]
        delivered.add((d, table_resolver.resolve(d,t) if table_resolver else _normalize_identifier(t)))
    hits = len(expected & actual)
    return dict(FR=int(required <= delivered and expected <= actual),
                table_count=len(delivered), table_hit=len(required & delivered), table_gold=len(required),
                Macro_Recall=hits/len(expected), Macro_Precision=hits/len(actual) if actual else 0.0,
                recall_hit=hits,
                recall_gold=len(expected), predicted=len(actual))


def table_metrics(gold, record, columns, resolver, catalog):
    """Assess the bridge output before pruning, even when column generation failed."""
    trace = (record or {}).get("stage_outputs") or {}
    result = columns
    if "completed_tables" in trace:
        db, = _selected_databases(record)
        tables = [dict(db_id=db, table=normalize_snowflake_table_name(db, t) if resolver else t)
                  for t in trace["completed_tables"]]
        result = column_metrics(gold, {"schema_linking": {"final": {"tables": tables}}},
                                resolver, catalog=catalog)
    n = result["table_count"]
    return {"FR-T": int(result["table_hit"] == result["table_gold"]),
            "P-T": result["table_hit"] / n if n else 0., "tables": n}


def llm_calls(record, method):
    value = _usage_value(record, "llm_calls")
    if value is None and method in ("bm25", "embedding", "sxfmr"):
        return 0
    if value is None:
        return None
    if not value.is_integer() or (method in ("bm25", "embedding", "sxfmr") and value):
        raise ValueError("Invalid LLM call count")
    return int(value)


def evaluate_payload(
    payload: Mapping[str, Any],
    gold_rows: Sequence[Mapping[str, Any]],
    path: Path,
    *,
    table_resolver: Spider2TableResolver | None = None,
    samples: list | None = None,
    catalog=None,
) -> dict[str, Any]:
    predictions = payload["predictions"]
    prediction_by_id = {str(record["id"]): record for record in predictions}
    gold_ids = {str(row["id"]) for row in gold_rows}

    la_correct = 0
    if len(prediction_by_id) != len(predictions) or len(gold_ids) != len(gold_rows):
        raise ValueError("Duplicate question ID in predictions or targets")
    full_recall = labeled = 0
    calls, macro, precision, inputs, outputs = [], [], [], [], []
    recalled = 0
    gold_column_total = 0
    predicted_column_total = 0
    ratio_total = 0.0
    matched_predictions = 0
    token_values: list[float] = []
    time_values: list[float] = []

    table_rows = []
    for gold in gold_rows:
        sample_id = str(gold["id"])
        prediction = prediction_by_id.get(sample_id)
        count = None
        time_value = None
        if prediction is not None:
            matched_predictions += 1
            count = llm_calls(prediction, payload["method"])
            if count is not None:
                calls.append(count)
            token_value = _usage_value(prediction, "total_tokens")
            time_value = _usage_value(prediction, "elapsed_seconds")
            if token_value is not None:
                token_values.append(token_value)
            if time_value is not None:
                time_values.append(time_value)

        correct_db = int(_selected_databases(prediction) == [str(gold["db_id"])])
        la_correct += correct_db

        in_tokens, out_tokens = split_usage(prediction, count)
        if in_tokens is not None:
            inputs.append(in_tokens)
        if out_tokens is not None:
            outputs.append(out_tokens)
        columns = column_metrics(gold, prediction, table_resolver, catalog=catalog)
        table = {}
        if columns is not None:
            table = table_metrics(gold, prediction, columns, table_resolver, catalog)
            table_rows.append(table)
        if samples is not None:
            samples.append(named(dict(id=sample_id, gold_db=gold["db_id"], llm_calls=count,
                                input_tokens=in_tokens, output_tokens=out_tokens, elapsed_seconds=time_value,
                                LA=correct_db if payload["method"] != "autolink" else None,
                                **table, **(columns or {"FR": None}))))
        if columns is None:
            continue
        labeled += 1
        macro.append(columns["Macro_Recall"])
        precision.append(columns["Macro_Precision"])
        full_recall += columns["FR"]
        recalled += columns["recall_hit"]
        gold_column_total += columns["recall_gold"]
        predicted_column_total += columns["predicted"]
        ratio_total += columns["predicted"] / columns["recall_gold"]

    total = len(gold_rows)
    model_names = payload["model_names"]
    relative_path = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
    scores = {
        "dataset": payload["dataset"],
        "method": payload["method"],
        "database_model": model_names["database_selection"],
        "schema_model": model_names["schema_linking"],
        "total_samples": total,
        "prediction_records": len(predictions),
        "matched_predictions": matched_predictions,
        "record_coverage": matched_predictions / total if total else None,
        "LA": la_correct / total if total and payload["method"] != "autolink" else None,
        "FR": full_recall / labeled if labeled else None,
        "column_samples": labeled,
        **{key: complete_mean([t[key] for t in table_rows], labeled)
           for key in ("FR-T", "P-T", "tables")},
        "Avg_LLM_Calls": sum(calls) / total if total and len(calls) == total else None,
        "llm_call_samples": len(calls),
        "Macro_Recall": complete_mean(macro, labeled),
        "Macro_Precision": complete_mean(precision, labeled),
        # Retain legacy micro and total-token diagnostics for old scripts only.
        "Recall": recalled / gold_column_total if gold_column_total else None,
        "Avg_Pred_Cols": predicted_column_total / labeled if labeled else None,
        "Avg_Gold_Cols": gold_column_total / labeled if labeled else None,
        "Avg_Ratio": ratio_total / labeled if labeled else None,
        "Avg_token": complete_mean(token_values, total),
        "Avg_Input_Tokens": complete_mean(inputs, total),
        "Avg_Output_Tokens": complete_mean(outputs, total),
        "Avg_time": complete_mean(time_values, total),
        "token_samples": len(token_values),
        "time_samples": len(time_values),
        "extra_predictions": len(set(prediction_by_id) - gold_ids),
        "prediction_file": str(relative_path),
    }


    return named(scores)


def named(row):
    labels = {"FR": "FR-C", "Macro_Recall": "R-C", "Macro_Precision": "P-C",
              "Recall": "micro_R-C"}
    return {labels.get(k, k): v for k, v in row.items()}
