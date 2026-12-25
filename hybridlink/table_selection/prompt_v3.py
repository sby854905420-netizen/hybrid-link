"""Project the shared V3 prompt onto the visible tables or physical columns."""
import re

from ..knowledge import clean_hint, definition
from ..selection_prompt import HINT_HEADER, messages
from .layout import _fields, _row, _value, cells, examples, format_example, identifier, meaning, pack


def _hint(hint, entries, hidden):
    hint = clean_hint(hint or "").strip()
    if hidden:
        hint = "\n".join(s for s in hint.splitlines() if not hidden(s)).strip()
    lines = [s for s in map(definition, entries) if s and not (hidden and hidden(s))]
    if hint:
        seen = {" ".join(s.split()) for s in hint.splitlines()}
        if hint.split() == "\n".join(lines).split():
            return hint
        lines = [s for s in lines if " ".join(s.split()) not in seen]
    if lines:
        lines.insert(0, HINT_HEADER + "\n")
    return "\n".join(filter(None, [hint, *lines]))


def _matcher(names):
    names = sorted(set(names), key=lambda s: (-len(s), s))
    if not names:
        return None
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)", re.I).search


class SchemaPrompt:
    """Cache public metadata for one database. Never insert its ID or retrieval scores."""

    def __init__(self, db, samples=None):
        self.tables = {t: [] for t in db["table_names"]}
        self.columns = {}
        physical = {}
        for j, (i, name) in enumerate(db["column_names"]):
            if i < 0 or name == "*":
                continue
            table = db["table_names"][i]
            key = physical[j] = (table, name)
            self.tables[table].append(key)
            values = (samples or {}).get(table, {}).get(name)
            if values is None:
                values = examples(db.get("sample_rows", {}).get(table, []), name)
            values = [v for v in values if v is not None and str(v).strip()][:3]
            desc = db["column_descriptions"][j] if db.get("column_descriptions") else None
            kind = db["column_types"][j] if db.get("column_types") else ""
            fields = {}
            if isinstance(desc, dict) and ("fields_meaning" in desc or "column_meaning" in desc):
                fields = desc.get("fields_meaning") or {}
                desc = desc.get("column_meaning")
            # Respect declared physical types. Text can contain a JSON-looking literal.
            if not kind or str(kind).lower() in ("json", "jsonb") or fields:
                values = [format_example(x) for x in values]
            is_json = (str(kind).lower() in ("json", "jsonb") or bool(fields)
                       or (not kind and any(isinstance(x, (dict, list)) for x in values)))
            fields = list(_fields(meaning(fields, False))) if isinstance(fields, dict) else []
            self.columns[key] = (is_json, meaning(desc, bool(values)), fields, values)

        self.pk = {}
        for group in db.get("primary_keys", []):
            for j in group if isinstance(group, list) else [group]:
                t, c = physical[j]
                self.pk.setdefault(t, []).append(c)
        self.edges = list(dict.fromkeys((physical[a], physical[b]) for a, b in db.get("foreign_keys", [])))

    def _column(self, key, hidden):
        def blocked(text):
            return hidden and hidden(text)

        is_json, desc, fields, values = self.columns[key]
        name = identifier(key[1])
        desc = None if desc and blocked(str(desc)) else desc
        if not is_json:
            samples = [_value(x) for x in values if not blocked(str(x))]
            return [_row(name, desc, samples)], False

        # Keep one real object intact, never assemble an example from separate rows.
        sample = next((pack(x) for x in values if not blocked(str(x))), None)
        lines = [cells(name, desc) + "|" + (sample.replace("|", r"\u007c") if sample else "-")]
        for path, text in fields:
            if text and not blocked(path) and not blocked(str(text)):
                lines.append(cells("  " + name + "." + path, text))
        return lines, True

    def prepare(self, level, question, tables, *, hint="", knowledge=(), columns=None):
        """Return the exact candidate vocabulary and system/user messages."""
        if level not in ("table", "column") or (columns is None) != (level == "table"):
            raise ValueError("Supply an explicit column pool only for column selection")
        tables = list(tables)
        if len(set(tables)) != len(tables) or not set(tables) <= self.tables.keys():
            raise ValueError("Expected distinct candidate table names from the catalog")
        pool = [key for t in tables for key in self.tables[t]]
        selected = pool if columns is None else [tuple(c) for c in columns]
        visible = set(selected)
        if len(visible) != len(selected) or not visible <= set(pool):
            raise ValueError("Unknown or duplicate candidate column")
        excluded = set(pool) - visible
        # Ordinary words in evidence and values may also be column names.
        hidden = _matcher(t + "." + c for t, c in excluded)
        context = _hint(hint, knowledge, hidden)
        blocks = []
        json_columns = nested = False
        for table in tables:
            keys = [k for k in self.tables[table] if k in visible]
            if not keys and level == "column":
                continue
            lines = [identifier(table)]
            pk = self.pk.get(table)
            if pk and all((table, c) in visible for c in pk):
                lines.append("PK " + ", ".join(map(identifier, pk)))
            for key in keys:
                rows, is_json = self._column(key, hidden)
                json_columns |= is_json
                nested |= len(rows) > 1
                lines.extend(rows)
            blocks.append("\n".join(lines))
        links = [f"{identifier(t)}.{identifier(c)} -> {identifier(u)}.{identifier(d)}"
                 for (t, c), (u, d) in self.edges if (t, c) in visible and (u, d) in visible]
        names = tables
        if level == "column":
            names = [t + "." + c for t, c in selected] + list(dict.fromkeys(t + ".*" for t, c in selected))
            if len(set(names)) != len(names):
                raise ValueError("Ambiguous physical column names")
        return names, messages(level, question, context, blocks, links, json_columns=json_columns, nested=nested)
