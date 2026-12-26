"""Export the four user messages for each dialect with placeholder data only."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avsql.prompt import DIALECT, Renderer
from avsql.stages import NO_RESULTS, message, observation, plan_note, rejection
from tool.prediction_store import canonical_sql_dialect

OUTPUT = Path(__file__).parent / "prompts"
DATASETS = ("MMQA", "BIRD", "LiveSQLBench", "Spider2")
STAGES = ("view", "plan", "generate", "review")


def placeholder_context(dataset):
    dialect = canonical_sql_dialect(dataset)
    snow = dialect == "snowflake"
    pg = dialect == "postgres"
    db = "{database_id}"
    table = "{schema}.{table}" if snow else "{table}"
    names = [db + "." + table] if snow else [table, "{related_table}"]
    cols = [[0, "{column}"]]
    types = ["{type}"]
    descriptions = ["{column_meaning}"]
    if not snow:
        cols.extend([[0, "{join_column}"], [1, "{key_column}"]])
        types.extend(["{type}", "{type}"])
        descriptions.extend(["", ""])
    if pg or snow:
        cols.append([0, "{document_column}"])
        types.append("JSONB" if pg else "VARIANT")
        descriptions.append(dict(column_meaning="{document_meaning}",
                                 fields_meaning={"{json_key}": "{field_meaning}"}) if pg else "")
    data = dict(db_id=db, table_names=names, column_names=cols, column_types=types,
                column_descriptions=descriptions, primary_keys=[] if snow else [[2]],
                foreign_keys=[] if snow else [[1, 2]])
    if dataset == "BIRD":
        data["value_descriptions"] = ["{value_description}", "", ""]
    knowledge = {db: [dict(id="{public_id}", knowledge="{knowledge_name}",
                           description="{description}", definition="{definition}")]} if pg else {}
    bundle = SimpleNamespace(databases=[data], dialect=dialect, knowledge=knowledge)
    hint = {"BIRD": "{hint}", "Spider2": "{external_document}"}.get(dataset)
    question = dict(id="template", question="{question}", external_knowledge=hint)
    tables = [dict(db_id=db, table=t) for t in ([table] if snow else names)]
    final = dict(tables=tables, columns=[dict(tables[i], column=c) for i, c in cols])
    row = dict(id="template", sql_dialect=dialect, schema_linking=dict(final=final),
               database_selection=dict(status="success", selected_db_ids=[db]))
    return Renderer(bundle).render(question, row)


def templates(dataset):
    ctx = placeholder_context(dataset)
    static = ctx.dialect == "snowflake"
    notes = []
    for stage in STAGES:
        yield message(ctx, stage, static=static, db=None if stage == "view" else "{database_id}", notes=notes)
        if stage == "plan":
            notes.append(plan_note("{plan}"))
        elif stage in ("view", "generate"):
            preview = NO_RESULTS if static else "{" + stage + "_preview}"
            notes.append(observation(stage, "{" + stage + "_sql}", preview))


def document(dataset):
    name = {"LiveSQLBench": "LiveSQLBench Large", "Spider2": "Spider2-Snow"}.get(dataset, dataset)
    dialect = DIALECT[canonical_sql_dialect(dataset)]
    parts = [f"# {name} · {dialect} · AV-SQL v2",
             "Each block is a complete user message on the successful four-stage path. "
             "Braced fields stand for actual data. The SQL output examples use angle brackets. "
             "Optional metadata sections disappear when there is no visible content. "
             "The schema repeats for each candidate database. A query locks the chosen database only after validation.",
             "If the probe fails, omit its SQL, observation and database lock. "
             "If a later query succeeds, use its database for review. Skip review when no final query is accepted."]
    for i, (stage, prompt) in enumerate(zip(STAGES, templates(dataset), strict=True), 1):
        parts.extend([f"## {i}. {stage.title()}", "````text\n" + prompt + "\n````"])
    parts.extend(["## Optional retry feedback",
                  "For a rejected probe or final query, the next attempt inserts this block immediately "
                  "before the stage instructions. The rejected response is limited to 3,000 characters.",
                  "```text\n" + rejection("{rejected_response}", "{validation_or_execution_error}") + "\n```"])
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    for name in DATASETS:
        (OUTPUT / (name + ".md")).write_text(document(name), encoding="utf-8")
