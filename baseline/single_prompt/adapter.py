"""Per-question Qwen4 generation. The caller owns routing, request logs and retries."""

from tool.knowledge import with_hint
from baseline.single_prompt.baseline_database_retrieval import database_schema_to_string
from config import MAX_GENERATION_TOKENS
from tool.requests import WindowExceeded
from tool.selection_contract import (
    qwen4_templates, render_qwen4_prompt, visible_database, visible_selection,
)
from tool.prediction_store import normalize_columns, normalize_tables
from tool.render_tools import SchemaTextRenderer
from tool.schema_selection import DbInfoSchemaStore


def build(method, bundle, *, tokenizer):
    """Share native schema caches, never predictions, across questions and seeds."""
    store = DbInfoSchemaStore(bundle.db_by_id, SchemaTextRenderer(tokenizer), bundle.knowledge)
    if method == "single_prompt":
        if not bundle.summaries or bundle.summaries.keys() != bundle.db_by_id.keys():
            raise ValueError("Single-Prompt requires all database summaries")
        return _SinglePrompt(bundle, store)
    raise ValueError(method)


def _result(db=None, *, db_call_count=0, error=None):
    status = "success" if db else ("failed" if error else "empty")
    selection = dict(status=status, selected_db_ids=[db] if db else [])
    if error:
        selection["message"] = str(error)
    return dict(database_selection=selection, db_call_count=db_call_count,
                schema_linking=dict(status="not_run", stages=[], final=dict(tables=[], columns=[])),
                column_candidates=[])


def _missing_schema(result, db):
    result["schema_linking"].update(
        status="failed", message=f"LookupError: No schema columns found for predicted database {db!r}."
    )
    return result


class _SinglePrompt:
    def __init__(self, bundle, store):
        self.bundle = bundle
        self.store = store
        self.summaries = database_schema_to_string({
            name: with_hint(text, store.hints.get(name))
            for name, text in bundle.summaries.items()
        })
        self.templates = qwen4_templates(bundle)

    def predict(self, question, chat, db=None):
        if db is not None:
            raise ValueError("Single-Prompt must predict its own database")
        prompt = render_qwen4_prompt(self.templates, "single_database", self.summaries, question)
        # Include preflight failures and all retries in the phase boundary. The
        # request log itself distinguishes sent requests from zero-call events.
        start = len(chat.requests)
        try:
            raw = chat(prompt, MAX_GENERATION_TOKENS, call=0)
        except WindowExceeded as exc:
            return _result(db_call_count=len(chat.requests) - start, error=exc)
        boundary = len(chat.requests) - start
        try:
            db = visible_database(raw, self.bundle.summaries)
        except (ValueError, RecursionError) as exc:
            return _result(db_call_count=boundary, error=exc)

        result = _result(db, db_call_count=boundary)
        if not db:
            return result
        schema = result["schema_linking"]
        records = self.store.get_column_records(db)
        if not records:
            return _missing_schema(result, db)
        prompt = render_qwen4_prompt(self.templates, "single_column",
                                      self.store.get_full_schema_text(db), question)
        try:
            raw = chat(prompt, MAX_GENERATION_TOKENS, call=1)
        except WindowExceeded as exc:
            schema.update(status="failed", message=str(exc))
            return result
        try:
            selected = visible_selection(raw, records, allow_wildcard=False)
        except (RecursionError, ValueError) as exc:
            schema.update(status="failed", message=str(exc))
            return result
        snowflake = self.bundle.name == "Spider2"
        tables = normalize_tables(db, list(selected), snowflake_three_part=snowflake)
        columns = normalize_columns(db, selected, snowflake_three_part=snowflake)
        schema.update(status="success" if columns else "empty", final=dict(tables=tables, columns=columns))
        return result
