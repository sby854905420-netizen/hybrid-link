"""One user message per AV-SQL stage. The preview CLI and live calls share this builder."""
import json

from tool.prompt_text import verify_prompt

VERSION = "avsql_v2"

VIEW = """## Stage 1 - Intermediate query
Choose one listed database. Probe one uncertainty that matters for the answer, such as a filter value,
a date format or join multiplicity. Use a small SELECT or WITH query and return at most five rows.
This probe is temporary. Its row limit and projection do not constrain the final answer."""

PLAN = """## Stage 2 - Query plan
Use the question and relevant evidence. A missing preview value does not rule out a match.
Identify the output grain, join paths, filters and calculations. Check for duplicated rows after joins.
Trace derived metrics to their inputs, units, time boundaries and business definitions.
Specify exactly which values the user wants, in order, including any sorting, ties and limits.

## Output
Return a short plain-text plan without SQL. Use this format
Grain: <one row per ...>
Sources and joins: <listed tables, join keys and multiplicity>
Filters and calculations: <conditions, grouping, formulas and units>
Result: <ordered output fields, sorting and limits>"""

GENERATE = """## Stage 3 - Final query
Write a self-contained query. Check the plan against the question. The probe is not a stored view.
Preserve the intended grain through joins and aggregation. Check NULLs, zero denominators,
units, time boundaries, rounding, ties and requested ordering.
Return only requested fields in the requested order. Keep helper columns inside subqueries.
For a single requested metric, return only that metric. Do not inherit the probe's LIMIT."""

REVIEW = """## Stage 4 - Review
Check the latest final query against the question and relevant evidence.
Verify the number, meaning and order of output fields. Remove unrequested helper fields.
Check join multiplicity, filters, grouping,
business formulas, units, NULLs, division, rounding, time boundaries, ties, sorting and limits.
A successful preview cannot prove correctness. An empty result can be correct."""

SQL_OUTPUT = """Return one complete read-only SELECT or WITH query in a single SQL code block.
Use the exact database ID in the first-line comment. Replace all angle-bracket placeholders.
Do not include explanations."""

VIEW_EXAMPLE = """```sql
-- database: <database_id>
SELECT DISTINCT <field> FROM <table> LIMIT 5
```"""

FINAL_EXAMPLE = """```sql
-- database: <database_id>
SELECT <requested_expressions> FROM <table_or_join>
```"""

STATIC = "Static checks only. No database results are available. Do not claim to have observed values."
PREVIEW = "Execution previews are limited to five rows and twelve columns. Values may be truncated."
NO_RESULTS = "Static checks only. No database results available."


def instruction(stage):
    if stage == "plan":
        return PLAN
    if stage == "review":
        output = "If correct, return exactly KEEP on its own. Otherwise, correct the query as follows.\n"
    else:
        output = ""
    task = {"view": VIEW, "generate": GENERATE, "review": REVIEW}[stage]
    example = VIEW_EXAMPLE if stage == "view" else FINAL_EXAMPLE
    return f"{task}\n\n## Output\n{output}{SQL_OUTPUT}\n{example}"


def observation(stage, query, result):
    return f"{stage} SQL:\n{query}\nObservation:\n{result}"


def plan_note(plan):
    return f"Plan:\n{plan}"


def rejection(response, error):
    return f"Rejected attempt:\n{response[:3000]}\nFeedback: {error}\nTry again within the same schema."


def message(ctx, stage, *, static, db=None, notes=(), feedback=""):
    pieces = [ctx.text]
    if ctx.legacy:
        from .legacy import instruction as stage_instruction
    else:
        stage_instruction = instruction
        pieces.append(STATIC if static else PREVIEW)
    if db:
        pieces.append(f"Locked database: {db}")
    for note in (*notes, feedback):
        if not note:
            continue
        try:
            verify_prompt(note)
        except ValueError:
            note = "JSON-escaped history: " + json.dumps(note, ensure_ascii=True)
        pieces.append(note)
    pieces.append(stage_instruction(stage))
    return "\n\n".join(pieces)
