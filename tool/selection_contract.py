"""Visible-candidate selection and shared Qwen4 prompt rendering."""
import json

from tool.knowledge import clean_hint
from config import TEMPLATES_ROOT
from tool.tools import render_prompt, resolve_hint
from tool.value_utils import resolve_external_knowledge


VISIBLE_SELECTION = "mdb_visible_v1"


def _q4_text(name):
    return (TEMPLATES_ROOT / "qwen4" / f"{name}.txt").read_text(encoding="utf8").strip()


def _examples(stage, orders):
    """Keep the original worked examples. Adapt the final example to the input naming style."""
    filenames = {"table": "extract_relevant_tables", "column": "extract_relevant_columns",
                 "single_column": "baseline_schema_linking"}
    native = (TEMPLATES_ROOT / "few_shot" / f"{filenames[stage]}.txt").read_text(encoding="utf8")
    marker = "### Example 1:"
    if native.count(marker) != 1 or native.count("### INPUT:") != 1:
        raise ValueError(f"Unexpected few-shot template for {stage}")
    examples = marker + native.split(marker)[1].split("### INPUT:")[0].rstrip()
    examples = examples.replace("\nHint (may be empty):\nNo hint\n", "")

    def response(columns):
        if stage == "table":
            answer = {"relevant_tables": [orders]}
        else:
            answer = {"relevant_columns": {orders: columns}} if columns else {}
        return json.dumps(answer, separators=(",", ":"))

    additional = render_prompt(_q4_text("count_examples"), ORDERS=orders, COUNT=response([]),
                               FILTER=response(["Status"]),
                               ALL=response(["*"] if stage == "column" else ["OrderID", "Status"]))
    return f"{examples}\n\n{additional}\n\n"


def qwen4_templates(bundle):
    """Build one four-stage prompt family from public catalog metadata only."""
    skeleton = _q4_text("prompt")
    qualified = any(table.count(".") == 2 for db in bundle.db_by_id.values()
                    for table in db["table_names"])
    if qualified:
        orders = "SHOP.SHOP.Orders"
        names = ("When a Table: line shows DB.SCHEMA.TABLE, copy all three parts. "
                 "For SHOP.SHOP.Orders the first SHOP is the database and the second is the schema. "
                 "Both are required, even when identical. Never shorten it to SHOP.Orders or Orders.")
    else:
        orders = "Orders"
        names = "When the Table: line shows Orders, copy Orders exactly. Do not add a database or schema."
    knowledge = ("External knowledge for database X only applies to X. "
                 "Use it to interpret definitions and formulas within that database only."
                 if bundle.knowledge else "Use only the supplied catalog and question evidence.")
    templates = {"output_contract": VISIBLE_SELECTION, "optional_evidence": True}
    templates["single_database"] = render_prompt(
        skeleton, TASK="Select one database for the question.",
        CATALOG="Each candidate starts with Database: followed by its name, then Tables: and a list of tables.",
        NAMES=f"For Database: SHOP and Tables: {orders}, the database name is SHOP.",
        KNOWLEDGE=knowledge, RULES=_q4_text("single_database"), EXAMPLES="",
        REMINDER='Return only {"relevant_database":"exact_database_name"} or {}.')
    for stage in ("table", "column", "single_column"):
        tables = stage == "table"
        target = "tables" if tables else "columns"
        rules = _q4_text(stage)
        if not tables:
            rules = _q4_text("columns") + "\n" + rules
        templates[stage] = render_prompt(
            skeleton, TASK=f"Identify the minimal set of physical {target} needed to answer the question.",
            CATALOG=_q4_text("schema"), NAMES=names, KNOWLEDGE=knowledge, RULES=rules,
            EXAMPLES=_examples(stage, orders),
            REMINDER=f'Return only the "relevant_{target}" JSON object or {{}}. '
                     'Copy entire Table: names exactly, including repeated qualifiers.')
    return templates


def resolve_selection_hint(templates, source, *, dataset_name=None, documents_dir=None):
    """Supply the identical evidence suffix to token counting and generation."""
    if not templates.get("optional_evidence"):
        return resolve_hint(source, dataset_name=dataset_name, documents_dir=documents_dir)
    text = resolve_external_knowledge(source, dataset_name=dataset_name, documents_dir=documents_dir)
    evidence = clean_hint(text or "").strip()
    return "\nEvidence: " + evidence if evidence else ""


def render_qwen4_prompt(templates, stage, schema_text, question):
    """Render a public question and a caller-supplied summary or visible catalog excerpt."""
    if stage not in ("table", "column", "single_database", "single_column"):
        raise ValueError(f"Unknown Qwen4 stage {stage}")
    return render_prompt(templates[stage], DATABASE_SCHEMAS=schema_text,
                         QUESTION=question["question"], HINT=resolve_selection_hint(templates, question))


def with_selection_rules(templates):
    """Tag the prompt pair explicitly so parsing never depends on instruction wording."""
    result = {"output_contract": VISIBLE_SELECTION}
    for stage in ("table", "column"):
        prompt = templates[stage]
        marker = "Rules (STRICT):"
        if prompt.count(marker) != 1:
            raise ValueError(f"Unexpected {stage} prompt")
        extra = (TEMPLATES_ROOT / f"mdb_{stage}_rules.txt").read_text(encoding="utf8").strip()
        if stage == "column":
            prompt = prompt.replace("- Values must be lists of column names from the provided schema excerpt.",
                                    '- Each value is a nonempty list of visible column names or ["*"].')
        result[stage] = prompt.replace(marker, marker + "\n" + extra)
    return result


def _unique_object(pairs):
    payload = dict(pairs)
    if len(payload) != len(pairs):
        raise ValueError("Duplicate key in selection JSON")
    return payload


def _selection(raw, key, kind):
    payload = json.loads(raw, object_pairs_hook=_unique_object)
    if payload == {}:
        return None
    if not isinstance(payload, dict) or set(payload) != {key} or not isinstance(payload[key], kind):
        raise ValueError(f"Expected a single {key} field or an empty object")
    return payload[key]


def visible_database(raw, names):
    selected = _selection(raw, "relevant_database", str)
    if selected is not None and selected not in names:
        raise ValueError("Unknown database in selection")
    return selected


def _check_names(names):
    if (not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected a list of unique, nonempty strings")


def visible_tables(raw, records):
    tables = _selection(raw, "relevant_tables", list) or []
    _check_names(tables)
    if not set(tables) <= {r["table_name"] for r in records}:
        raise ValueError("Unknown or invisible table in selection")
    return tables


def visible_selection(raw, records, *, allow_wildcard=True):
    """Resolve Table.* against the model's actual input, never against hidden columns."""
    chosen = _selection(raw, "relevant_columns", dict) or {}
    visible = {}
    for row in records:
        table, column = row["table_name"], row["column_name"]
        if column != "*":
            visible.setdefault(table, {})[column] = None
    result = {}
    for table, columns in chosen.items():
        _check_names(columns)
        if table not in visible or not columns:
            raise ValueError(f"Unknown table or empty column list for {table!r}")
        if allow_wildcard and columns == ["*"]:
            result[table] = list(visible[table])
        elif "*" in columns or not set(columns) <= visible[table].keys():
            raise ValueError(f"Mixed wildcard or invisible column in {table!r}")
        else:
            result[table] = columns
    return result
