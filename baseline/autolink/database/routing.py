"""Bind physical table references to one candidate without access to target labels."""
from tool.prediction_store import split_qualified_identifier

SAFE_FUNCTIONS = frozenset("""
abs avg ceil ceiling coalesce count date date_part date_trunc dense_rank exp extract
first_value floor greatest if lag last_value lead least left length lower max min
nullif rank right round row_number sqrt stddev stddev_pop stddev_samp substring sum
timestamp_trunc trim upper cast try_cast current_date current_timestamp
char_length concat concat_ws str_position replace split_part to_char to_date
array_agg array_length json_extract json_extract_scalar jsonb_extract_path_text
and or not rand random time_to_str ts_or_ds_to_date
""".split())


def bind(sql, names, dialect):
    import sqlglot
    from sqlglot import exp
    from sqlglot.optimizer.scope import traverse_scope
    if not isinstance(sql, str) or len(sql) > 32768:
        raise ValueError("Expected a short SQL query")
    trees = sqlglot.parse(sql, read=dialect)
    if len(trees) != 1 or not isinstance(trees[0], (exp.Select, exp.SetOperation)):
        raise ValueError("Only one SELECT is permitted")
    tree = trees[0]
    for node in tree.walk():
        if isinstance(node, (exp.DML, exp.DDL, exp.Into, exp.Lock, exp.Command, exp.Parameter,
                             exp.Placeholder, exp.SessionParameter, exp.Dot)):
            raise ValueError("Unsupported SQL expression")
        if isinstance(node, exp.Func) and not isinstance(node, exp.Exists):
            key = node.name if isinstance(node, exp.Anonymous) else node.sql_name()
            if key.lower() not in SAFE_FUNCTIONS:
                raise ValueError("Function unavailable in read-only exploration")
    refs = []
    qualifiers = {}
    for scope in traverse_scope(tree):
        for _, (_, source) in scope.selected_sources.items():
            if isinstance(source, exp.Table):
                if not isinstance(source.this, exp.Identifier):
                    raise ValueError("Only physical tables are supported")
                refs.append(source)
                if not source.alias:
                    # sqlglot includes correlated references from children in scope.columns.
                    for col in scope.columns + list(scope.stars):
                        if isinstance(col, exp.Column) and col.table.casefold() == source.name.casefold():
                            qualifiers.setdefault(id(col), source)
    if not refs:
        raise ValueError("Reference a candidate table")
    snow = dialect == "snowflake"
    owners = set()
    for ref in refs:
        if ref.catalog and not snow:
            raise ValueError("Use database.table")
        owner = ref.catalog if snow else ref.db
        if owner:
            owners.add(owner.casefold())
    if len(owners) > 1:
        raise ValueError("Cross-database query")
    resolved = []
    for ref in refs:
        matches = []
        for db, tables in names.items():
            if owners and db.casefold() not in owners:
                continue
            for table in tables:
                parts = split_qualified_identifier(table) if snow else (table,)
                if not parts or parts[-1].strip('"').casefold() != ref.name.casefold():
                    continue
                if snow and (len(parts) != 3 or (ref.db and
                        parts[-2].strip('"').casefold() != ref.db.casefold())):
                    continue
                matches.append((db, table))
        if len(matches) != 1:
            raise ValueError("Unknown or ambiguous table. Specify a unique qualified name")
        db, table = matches[0]
        resolved.append(db)
        if snow:
            src = sqlglot.parse_one(table, read="snowflake", into=exp.Table)
            for key in ("catalog", "db", "this"):
                ref.set(key, src.args[key])
        else:
            ref.set("db", exp.to_identifier("public") if dialect == "postgres" else None)
            ref.set("this", exp.to_identifier(table, quoted=True))
    if len(set(resolved)) != 1:
        raise ValueError("Cross-database query")
    for col in tree.find_all(exp.Column):
        owner = col.catalog if snow else col.db
        if owner and owner.casefold() != db.casefold():
            raise ValueError("Cross-database column")
        ref = qualifiers.get(id(col))
        if ref is not None:
            col.set("table", ref.this.copy())
            if snow and col.db:
                col.set("db", ref.args["db"].copy())
                col.set("catalog", ref.args["catalog"].copy())
        if not snow:
            col.set("db", None)
    return db, tree.sql(dialect=dialect, comments=False)
