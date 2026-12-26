"""Fail closed on unresolved physical references. A second boundary lives in the DB."""
import re

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.schema import MappingSchema

from .functions import PG_ROW_FUNCTIONS, function_name, permitted


class Rejected(ValueError):
    """No details from the hidden catalog may be passed to the model."""


def unpack(answer, owners):
    blocks = re.findall(r"\x60{3}(?:sql|sqlite|postgresql|snowflake)?\s*(.*?)\x60{3}", answer, re.S | re.I)
    if len(blocks) > 1:
        raise Rejected("Return exactly one SQL block.")
    query = (blocks[0] if blocks else answer).strip()
    header = re.match(r"--\s*database\s*:\s*([^\n]+)\n", query, re.I)
    if header:
        db = header[1].strip()
        query = query[header.end():].strip()
    elif len(owners) == 1:
        db = next(iter(owners))
    else:
        raise Rejected("Specify one listed database in the first line.")
    if db not in owners:
        raise Rejected("Use only the selected database.")
    return db, query


def validate(query, tables, dialect):
    if dialect not in ("sqlite", "postgres", "snowflake"):
        raise Rejected("Unsupported SQL dialect.")
    try:
        return _check(query, tables, dialect)
    except Rejected:
        raise
    except (sqlglot.errors.SqlglotError, ValueError, TypeError, KeyError, RecursionError, IndexError):
        raise Rejected("Cannot resolve SQL using only the listed schema. Check names and aliases.") from None


def _postgres_bindings(tree):
    """Normalize PostgreSQL references in the validation AST only."""
    # In chained JSON operators SQLGlot can represent alias.column as Dot.
    # Bind exactly two identifiers as a column for qualification. Other Dot
    # nodes (including qualified function calls) remain forbidden.
    for dot in list(tree.find_all(exp.Dot)):
        if (isinstance(dot.parent, (exp.JSONExtract, exp.JSONExtractScalar))
                and dot.parent.this is dot and isinstance(dot.this, exp.Identifier)
                and isinstance(dot.expression, exp.Identifier)):
            dot.replace(exp.Column(this=dot.expression, table=dot.this))

    # A set-returning function in FROM can reference preceding tables without
    # an explicit LATERAL keyword. Keep every argument in the scope traversal.
    for table in list(tree.find_all(exp.Table)):
        call = table.this
        if not isinstance(call, exp.Anonymous) or function_name(call) not in PG_ROW_FUNCTIONS:
            continue
        if any(v for k, v in table.args.items() if k not in ("this", "alias")):
            raise Rejected("Use unqualified built-in functions only.")
        alias = table.args.get("alias") or exp.TableAlias(this=exp.to_identifier(function_name(call)))
        table.replace(exp.Lateral(this=call, alias=alias))

    for source in tree.find_all(exp.Lateral):
        call = source.this
        if not isinstance(call, exp.Anonymous) or function_name(call) not in PG_ROW_FUNCTIONS:
            continue
        alias = source.args.get("alias")
        if not alias:
            alias = exp.TableAlias(this=exp.to_identifier(function_name(call)))
            source.set("alias", alias)
        outputs = PG_ROW_FUNCTIONS[function_name(call)]
        if source.args.get("ordinality"):
            outputs += ("ordinality",)
        columns = list(alias.args.get("columns") or ())
        if len(columns) > len(outputs):
            raise Rejected("Invalid function output aliases.")
        columns.extend(exp.to_identifier(c) for c in outputs[len(columns):])
        alias.set("columns", columns)


def _check(query, tables, dialect):
    if not query or len(query) > 32768 or "\x00" in query:
        raise Rejected("Invalid query size.")
    statements = sqlglot.parse(query, read=dialect)
    if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
        raise Rejected("Only one read-only SELECT or WITH query is allowed.")
    tree = normalize_identifiers(statements[0], dialect=dialect)
    if dialect == "postgres":
        _postgres_bindings(tree)
    for node in tree.walk():
        if isinstance(node, (exp.DML, exp.DDL, exp.Into, exp.Lock, exp.Command, exp.Parameter,
                             exp.Placeholder, exp.SessionParameter, exp.Dot, exp.Pragma, exp.Hint)):
            raise Rejected("Unsupported SQL construct.")
        if isinstance(node, exp.Star) and not isinstance(node.parent, exp.Count):
            raise Rejected("List output columns explicitly.")
        if isinstance(node, exp.Join) and (node.args.get("using") or node.args.get("method")):
            raise Rejected("Use an explicit join condition.")
        if isinstance(node, exp.With) and node.args.get("recursive"):
            raise Rejected("Recursive queries are disabled.")
        if isinstance(node, exp.Func) and not permitted(node, dialect):
            if dialect == "sqlite":
                name = function_name(node)
                if name in {"year", "month", "day"}:
                    raise Rejected("Use SQLite strftime() on a supported date format.")
                if name in {"left", "right", "pad"}:
                    raise Rejected("Use SQLite substr() or printf() for text slicing or padding.")
            raise Rejected("Use standard read-only SQL functions.")
        if isinstance(node, exp.DataType) and re.search(r"\b(REG\w+|OID|USER-DEFINED)\b", node.sql(), re.I):
            raise Rejected("Unsupported cast.")
    # sqlglot normalizes unquoted identifiers by dialect. Catalog names are physical.
    key = str.lower if dialect == "sqlite" else str
    schema = {}
    physical = set()
    for table, cols in tables.items():
        parts = table.split(".") if dialect == "snowflake" else [table]
        physical.add(tuple(map(key, parts)))
        sub = schema
        for part in parts[:-1]:
            sub = sub.setdefault(part, {})
        # sqlglot interprets an empty mapping as unknown schema. A NUL cannot
        # occur in an accepted statement, so this still permits COUNT(*) only.
        sub[key(parts[-1])] = {key(c): "UNKNOWN" for c in cols} or {"\x00": "UNKNOWN"}
    reached = False
    visited = set()
    for scope in traverse_scope(tree):
        for _, (ref, source) in scope.selected_sources.items():
            if isinstance(ref, exp.Table):
                visited.add(id(ref))
            if isinstance(source, exp.Table):
                if not isinstance(source.this, exp.Identifier) or tuple(p.name for p in source.parts) not in physical:
                    raise Rejected("Use only listed physical tables with the displayed qualification.")
                reached = True
    if not reached or any(id(t) not in visited for t in tree.find_all(exp.Table)):
        raise Rejected("Query must read a listed table.")
    qualify(tree, dialect=dialect, schema=MappingSchema(schema, dialect=dialect, normalize=False),
            infer_schema=False, expand_stars=False, validate_qualify_columns=True)
    return {cte.alias.casefold() for cte in tree.find_all(exp.CTE)}
