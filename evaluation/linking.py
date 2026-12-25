"""Shared quality and per-question cost primitives for the paper tables."""
import math
from collections import defaultdict


def physical_catalog(databases, resolver=None):
    names = defaultdict(set)
    for db in databases:
        owner = db["db_id"]
        tables = [resolver.resolve(owner, t) if resolver else t for t in db["table_names"]]
        for index, column in db["column_names"]:
            if index >= 0 and column != "*":
                names[owner, tables[index]].add(column)
    return dict(names)


def expand(columns, catalog):
    result = set()
    for db, table, column in columns:
        if column == "*":
            if not catalog or not catalog.get((db, table)):
                raise ValueError(f"Unresolved wildcard {db}.{table}.*")
            result.update((db, table, c) for c in catalog[db, table])
        else:
            result.add((db, table, column))
    return result


def token_pair(event):
    usage = event.get("usage") or {}
    def read(name, alias):
        values = [source[k] for source in (event, usage) for k in (name, alias)
                  if source.get(k) is not None]
        if not values:
            return None
        if any(type(x) is not int or x < 0 or x != values[0] for x in values):
            raise ValueError(f"Invalid {name} counters")
        return values[0]
    left = read("input_tokens", "prompt_tokens")
    right = read("output_tokens", "completion_tokens")
    total = read("total_tokens", "total_tokens")
    if None not in (left, right, total) and left + right != total:
        raise ValueError("Inconsistent token totals")
    return left, right


def split_usage(record, calls):
    if record is None or record.get("usage") is None:
        return None, None
    total = record.get("usage", {}).get("linking_total", {})
    direct = token_pair(total)
    if calls == 0:
        if total.get("total_tokens") or any(direct):
            raise ValueError("LLM tokens with zero calls")
        return 0, 0
    stages = record.get("stage_outputs") or {}
    events = [e for stage in ("database_selection", "schema_linking")
              for e in stages.get(stage, []) if e.get("llm_calls", 1)]
    if not events:
        return direct
    if calls is not None and len(events) != calls:
        raise ValueError("Request log and LLM count disagree")
    values = list(map(token_pair, events))
    pair = []
    for i, field in enumerate(zip(*values)):
        value = sum(field) if None not in field else direct[i]
        if direct[i] is not None and direct[i] != value:
            raise ValueError("Token logs disagree")
        pair.append(value)
    if None not in pair and total.get("total_tokens") not in (None, sum(pair)):
        raise ValueError("Token logs disagree with total")
    return tuple(pair)


def complete_mean(values, n):
    return math.fsum(values) / n if n and len(values) == n else None
