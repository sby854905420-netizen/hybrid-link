def database_schema_to_string(
    database_schemas: dict[str, str],
) -> str:
    schema_chunks = [database_schemas[key] for key in database_schemas.keys()]
    return ("\n" + "=" * 80 + "\n").join(schema_chunks).strip()
